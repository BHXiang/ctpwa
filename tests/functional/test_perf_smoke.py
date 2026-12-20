"""功能层（functional）：宽松性能/kernel 健康 smoke canary（marker ``perf``）。

设计依据：``doc/pytest-development-guide.md`` §6.2。只抓"明显写错"的量级/结构问题，
不追求精确 benchmark；真正性能回归留给同硬件独占 runner 的 ``bench_fitloop.py`` /
``benchmark_baseline.py`` / ``perf_probe.py``。

判据按确定性从高到低排列（本文件顺序即执行顺序；结构测试先跑）：

1. **launch/plan 结构不变量**（确定性最高）
   - ``getFreeBlockInfo()``（初始 forward 前快照）逐字段比对
     ``tests/baselines/perf_smoke_structure.json``：``nSL`` / ``nEv`` / ``nPolar`` /
     ``nSigma`` / ``nNodes`` / ``slot_names`` / ``L`` / ``S`` / 节点元数据；
   - ``nEv`` 是 GPU0 的 resident 事件数，按 ``sum(ceil(n_sample / nGpus))`` 由
     配置 + 数据文件派生（CPU 上等于样本总数）；
   - 模型维度（``n_amplitudes`` / ``n_polarizations`` / ``nSLvectors`` / ``nTheta``）
     与配置派生一致；多自由块/多链配置不退化成单 block，全固定配置不暴露空 free block；
   - **launch 形状**只做源码公式推导校验（``blockDim=256``、``gridDim=ceil(nSL*nEv/256)``、
     ``polMode`` 按 ``nPolar`` 分档 A256/A512/A1024/B16，见
     ``benchmark_baseline._amp_launch_estimate`` 与 ``src/amplitude/AmpGen.cu``），
     **明确不是 profiler 实测**；真实 launch 需 GPU host + ``ncu/nsys`` 核验。

2. **kernel 资源静态合同交叉检查**
   - 完整解析/阈值断言归 ``tests/contracts/test_kernel_resources.py``（不再重复实现）；
   - 本文件只做交叉检查：baseline schema/阈值余量、``computeModWithInterference`` 桶的
     STACK/REG/SHARED 与当前 ``ctpwa/_cuda.so`` 是否一致（stale baseline 检测）、热 kernel
     家族实测是否在 baseline 上限内。纯 CPU 构建（无 ``_cuda.so``/``cuobjdump``）显式 skip。

3. **分配、事件边界与缩放**
   - ``getIntensity`` 扫 ``N ∈ {0,1,31,32,33,127,128,129,255,256,257,1023,1024,1025,
     65535,70000}``（warp/block/大块边界，且 65535/70000 跨 batch API cap）；
     断言形状/有限/非负、前缀 ``I[:k]`` 与独立小 N 调用一致、尾块 ``I[-t:]`` 无漏；
   - ``generateMC``：weighted 模式扫正 N 全集合（含 65535/70000），断言形状/有限且
     ``weights == getIntensity(events)``；unweighted 模式扫 warp/block 边界子集；N=0 显式报错；
   - ``writeResult``：单次分析构造的"边界混合"配置（data=33 / phsp=257 / bkg=129 /
     phsp_truth=1025；``CTPWA_TRUTH_BATCH=128``、``CTPWA_WR_BATCH=128``）覆盖 32/128/256/1024
     事件边界与 1 事件尾块（多卡时尾块 ``active_gpus<cap``），检查 ROOT 矩阵归一化/闭合、
     ``integrals`` 的 N/W/npartials、误差矩阵与写后 NLL 有限。注：分波桶边界
     （50/200/1000 分波、``N_PAIRS`` 桶）由 kernel 资源合同（STACK 规则）覆盖，不在运行时重复；
   - 分配**分两套账户**：CPU 用 ``support.ledger`` 的真实 AllocLedger（``internal``），
     断言 ``getIntensity`` 的峰值符合 ``batch_api_cache`` 计划、随块数而非事件数增长、
     重复调用 live 不累积；CUDA 用 Torch allocator（``memory_allocated``/
     ``max_memory_allocated``）单独记账，并用 ``_memory_ledger`` 的 native region 对账；
     两者不混用；
   - 缩放：``getIntensity`` N=1k vs 10k 墙钟比落在宽松带 ``[0.2, 30]``（只抓 O(N²) 或
     严重串行化）；高负载/无卡环境记 ``NOT_EVALUATED`` 并 skip。

4. **宽松墙钟 canary**（最易受负载影响，放最后）
   - ``simple`` / ``eff2`` / ``with_trans`` / ``ident4``；每个 analysis 只构造一次
     （模块 fixture），init 单独记录、不计入 per-call；warmup 2 次后取 median
     （NLL/grad 6 次、Hessian 3 次）；GPU 用 ``torch.cuda.Event`` + sync，CPU 记录
     ``torch.get_num_threads()`` / ``OMP_NUM_THREADS``；
   - 阈值来自 ``tests/baselines/perf_smoke_baseline.json`` + ``support.perf`` 默认宽松上限；
     默认绝对上限，``CTPWA_PERF_STRICT=1`` 用 10× 记录基线（缺键退回绝对上限并写 warning）；
   - 负载保护：测量前/后 ``support.perf.environment_check()`` 不满足（如
     ``loadavg > 0.8*cpu_count``）记 ``NOT_EVALUATED``（test skip 且 reason 以
     ``NOT_EVALUATED`` 开头），**不算 PASS**；
   - 结果写 ``build/test-artifacts/perf_smoke.json``（含 status/backend/build_info/
     设备名/init/median/min/样本数/阈值），供 ``support.reporting`` 单列 NOT_EVALUATED；
   - 附带 ``Hessian/NLL ≤ 200×`` 的量级检查（只抓 Hessian 退化/串行化）。

运行：
  CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/functional/test_perf_smoke.py -q --tb=short
  CTPWA_DEVICE=cpu CTPWA_PERF_STRICT=1 python3 -m pytest tests/functional/test_perf_smoke.py -q
  CTPWA_DEVICE=cuda python3 -m pytest tests/functional/test_perf_smoke.py -m perf -q

说明：GPU/multigpu 用例在 ``tests/hardware/``；本文件后端通用（CPU 构建跑 CPU，
CUDA 构建跑 CUDA 单卡；多卡时结构期望按 nGpus 派生）。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support import artifacts
from support import perf as perf_support
from support.asserts import assert_close, assert_finite
from support.configs import (
    absolutize_data_paths,
    read_config,
    replace_exact,
    write_config,
)
from support.ledger import (
    alloc_ledger,
    fit_plan,
    ledger_disable,
    ledger_reset,
    ledger_rows,
    region_bytes,
)
from support.params import make_params
from support.paths import BASELINES_DIR, CONFIGS_DIR, DATA_DIR, REPO_ROOT, TESTS_DIR
from support.root_io import read_root_matrices, root_keys

pytestmark = pytest.mark.perf

#: 结构期望表覆盖的配置（hess_mult 全固定，专门验证"无 free block"不退化）。
STRUCTURE_CONFIGS = ("simple", "eff2", "with_trans", "hess_mult", "ident4")
#: 墙钟 canary 配置（每个 analysis 只构造一次）。
TIMING_CONFIGS = ("simple", "eff2", "with_trans", "ident4")
#: 事件边界扫描集合：warp(32)/block(256)/大块 + 跨 batch API cap（simple cap=10000）。
EVENT_BOUNDARY_NS = (
    0,
    1,
    31,
    32,
    33,
    127,
    128,
    129,
    255,
    256,
    257,
    1023,
    1024,
    1025,
    65535,
    70000,
)
#: unweighted generateMC 只扫 warp/block 边界（拒绝采样在大 N 下慢且统计噪声大）。
UNWEIGHTED_GENMC_NS = (1, 31, 32, 33, 127, 128, 129, 255, 256, 257)

#: 结构表参与比对的字段（node_free_mask 不在其中：forward 前是 0xFFFFFFFF 占位，
#: forward 后是实际 mask，不是结构不变量）。
_BLOCK_FIELDS = (
    "cas_idx",
    "site",
    "nSL",
    "nEv",
    "nPolar",
    "nSigma",
    "nNodes",
    "L",
    "S",
    "slot_names",
    "all_params",
    "node_mass",
    "node_bfd",
    "node_lmin",
    "node_hasbf",
    "node_type",
    "node_param_off",
    "node_param_cnt",
    "node_particle",
    "node_daug1",
    "node_daug2",
)

#: 事件边界混合配置：data=33(刚过 32)、bkg=129(刚过 128)、phsp=257(刚过 256)、
#: phsp_truth=1025(刚过 1024)；CTPWA_TRUTH_BATCH/WR_BATCH=128 让 257/1025 出现
#: "整块 + 1 事件尾块"，多卡时尾块 batch=1 < nGpus（active_gpus<cap）。
WRITE_MIX_COUNTS = {"data": 33, "phsp": 257, "bkg": 129, "phsp_truth": 1025}
WRITE_MIX_TRUTH_BATCH = 128
WRITE_MIX_WR_BATCH = 128

#: getIntensity 前缀/尾块一致性的容差（同一事件在不同 batch 大小下应等价；
#: CUDA hybrid 只影响单事件内部舍入，不改变事件切分，故可较紧）。
PREFIX_RTOL = 1e-8
PREFIX_ATOL = 1e-10
#: generateMC weighted 的 weights 与 getIntensity 同口径。
GENMC_W_RTOL = 1e-8
GENMC_W_ATOL = 1e-10
#: 1k vs 10k 墙钟缩放宽松带（只抓 O(N²)/严重串行化；O(N²) 约为 100×）。
SCALE_RATIO_MIN = 0.2
SCALE_RATIO_MAX = 30.0
#: Hessian/NLL 中位数比宽松上限。
HESSIAN_OVER_NLL_MAX = 200.0

#: 墙钟 canary 的 warmup / repeats（guide §6.2.4：NLL/grad 5–7 次，Hessian 3–5 次）。
TIMING_WARMUP = 2
TIMING_REPEATS = 6
HESSIAN_REPEATS = 3


# ---------------------------------------------------------------------------
# 通用 helpers
# ---------------------------------------------------------------------------
def _context(config: str, **extra) -> dict:
    """失败信息/上下文：backend + build_info + 配置名 + 额外字段。"""
    ctx = {
        "config": config,
        "backend": ctpwa.backend(),
        "precision": ctpwa.build_info().get("precision"),
    }
    ctx.update(extra)
    return ctx


def _device_for_backend():
    return perf_support.current_device()


def _is_cuda_device(dev) -> bool:
    """是否真正落在 CUDA 设备上（CPU 构建 + 有卡的机器上 dev 仍是 cpu）。

    与 ``support.perf.sync/measure`` 同口径：只有设备本身是 CUDA 且
    ``torch.cuda.is_available()`` 时才允许调用 ``torch.cuda.*`` 设备接口。
    """
    return torch.device(dev).type == "cuda" and torch.cuda.is_available()


def _backend() -> str:
    return perf_support.current_backend()


class _AnalysisCache:
    """模块级 analysis 缓存：每个配置只构造一次，teardown 统一 release。"""

    def __init__(self):
        self._cache: dict[str, object] = {}
        self.init_ms: dict[str, float] = {}

    def get(self, name: str):
        if name not in self._cache:
            t0 = time.perf_counter()
            ana = ctpwa.analysis(str(CONFIGS_DIR / f"{name}.yml"))
            self.init_ms[name] = (time.perf_counter() - t0) * 1e3
            self._cache[name] = ana
        return self._cache[name]

    def close(self) -> None:
        for ana in reversed(list(self._cache.values())):
            try:
                ana.release()
            except Exception:  # noqa: BLE001 - teardown 不掩盖原失败
                pass
        self._cache.clear()


@pytest.fixture(scope="module")
def analysis_cache():
    cache = _AnalysisCache()
    try:
        yield cache
    finally:
        cache.close()


@pytest.fixture(scope="module")
def perf_results(analysis_cache):
    """收集墙钟/缩放条目的三态结果，模块结束时写 perf_smoke.json。"""
    entries: list[dict] = []
    yield entries
    if entries:
        meta = artifacts.backend_facts()
        meta.update(
            {
                "torch_num_threads": int(torch.get_num_threads()),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "configs": {
                    name: {
                        "path": f"tests/configs/{name}.yml",
                        "init_ms": round(float(analysis_cache.init_ms.get(name, float("nan"))), 3),
                    }
                    for name in TIMING_CONFIGS
                },
                "method": {
                    "warmup": TIMING_WARMUP,
                    "nll_grad_repeats": TIMING_REPEATS,
                    "hessian_repeats": HESSIAN_REPEATS,
                    "init_excluded_from_per_call": True,
                    "gpu_timing": "torch.cuda.Event + synchronize",
                    "cpu_timing": "time.perf_counter",
                },
            }
        )
        perf_support.write_results(entries, meta=meta)


@pytest.fixture(scope="module")
def structure_baseline() -> dict:
    path = BASELINES_DIR / "perf_smoke_structure.json"
    assert path.exists(), f"缺少结构期望表 {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("schema") == 1, f"结构期望表 schema 不支持: {data.get('schema')!r}"
    assert data["launch_rules"]["measured_by_profiler"] is False
    return data


def _load_phsp_events_all() -> torch.Tensor:
    arr = np.loadtxt(DATA_DIR / "test_phsp.dat")
    return torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)


_PHSP_EVENTS = None


def _phsp_events(n: int) -> torch.Tensor:
    """取前 n 个合法 3 体事件（不足则重复平铺），用于 getIntensity/generateMC 边界扫描。"""
    global _PHSP_EVENTS
    if _PHSP_EVENTS is None:
        _PHSP_EVENTS = _load_phsp_events_all()
    n = int(n)
    if n <= 0:
        return _PHSP_EVENTS[:0].contiguous()
    reps = (n + _PHSP_EVENTS.shape[0] - 1) // _PHSP_EVENTS.shape[0]
    return _PHSP_EVENTS.repeat(reps, 1, 1)[:n].contiguous()


_DATA_LINE_RE = re.compile(
    r'^\s*(phsp|data|bkg)\s*:\s*\[\s*dat\s*,\s*"([^"]+)"\s*\]', re.M
)
_ORDER_RE = re.compile(r"order:\s*\[([^\]]*)\]", re.M)


def _derive_sample_events(config_name: str) -> dict[str, int]:
    """从 config + 数据文件独立数出各 resident 样本的事件数（不依赖期望表）。

    只数 phsp/data/bkg（与旧 benchmark_baseline._event_counts 同口径；phsp_truth 不驻留）。
    """
    text = read_config(config_name)
    m = _ORDER_RE.search(text)
    assert m, f"{config_name}: 配置缺少 Data.order"
    n_final = len([x for x in m.group(1).split(",") if x.strip()])
    assert n_final > 0, f"{config_name}: Data.order 无法解析"
    counts: dict[str, int] = {}
    for key, raw in _DATA_LINE_RE.findall(text):
        p = Path(raw)
        if not p.is_absolute():
            cand = TESTS_DIR / p
            if not cand.exists():
                cand = DATA_DIR / p.name
            p = cand
        assert p.exists(), f"{config_name}: 数据文件不存在 {p}"
        n_lines = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        assert n_lines % n_final == 0, (
            f"{config_name}: {p} 行数 {n_lines} 不是末态数 {n_final} 的整数倍"
        )
        counts[key] = n_lines // n_final
    assert "phsp" in counts and "data" in counts, (
        f"{config_name}: 缺少 resident 的 phsp/data 样本: {sorted(counts)}"
    )
    return counts


def _expected_gpu0_events(sample_events: dict[str, int], n_gpus: int) -> int:
    """``getFreeBlockInfo()`` 只描述 GPU0：按 ``splitEventsAcrossGpus`` 派生 GPU0 事件数。

    splitEventsAcrossGpus 对每个样本分别 base=val//n_gpus、余数给低编号卡；GPU0 得到
    floor + (rem>0) = ceil(val/n_gpus)。resident 事件数是各样本之和。
    """
    assert n_gpus >= 1
    return sum((int(n) + n_gpus - 1) // n_gpus for n in sample_events.values())


def _pol_mode_from_rules(n_polar: int, buckets: list[dict]) -> str:
    for entry in buckets:
        max_n = entry.get("max_n_polar")
        if max_n is None or n_polar <= int(max_n):
            return str(entry["mode"])
    raise AssertionError(f"launch_rules.pol_mode_buckets 无法匹配 nPolar={n_polar}")


def _assert_numeric_or_equal(
    field: str,
    actual,
    expected,
    *,
    ctx: dict,
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
) -> None:
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), (
            f"字段 {field} 长度/类型不匹配: actual={actual!r} expected={expected!r} | {ctx}"
        )
        for i, (a, e) in enumerate(zip(actual, expected)):
            if isinstance(e, (int, float)) and not isinstance(e, bool):
                assert math.isclose(
                    float(a), float(e), rel_tol=rel_tol, abs_tol=abs_tol
                ), f"字段 {field}[{i}] 不匹配: actual={a!r} expected={e!r} | {ctx}"
            else:
                assert a == e, f"字段 {field}[{i}] 不匹配: actual={a!r} expected={e!r} | {ctx}"
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert math.isclose(
            float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol
        ), f"字段 {field} 不匹配: actual={actual!r} expected={expected!r} | {ctx}"
    else:
        assert actual == expected, (
            f"字段 {field} 不匹配: actual={actual!r} expected={expected!r} | {ctx}"
        )


# ---------------------------------------------------------------------------
# 判据 1：launch/plan 结构不变量（确定性最高，最先）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("config_name", STRUCTURE_CONFIGS)
def test_launch_plan_structure_invariants(
    config_name, analysis_cache, structure_baseline
):
    """结构不变量：free block 字段/模型维度/每卡事件数与配置+期望表一致。

    期望表：``tests/baselines/perf_smoke_structure.json``（CPU forward 前快照）；
    ``nEv`` 为 GPU0 resident 事件数，多卡时按 ``splitEventsAcrossGpus`` 派生。
    """
    ana = analysis_cache.get(config_name)
    exp = structure_baseline["configs"][config_name]
    n_gpus = int(ana.getNDevices())
    ctx = _context(config_name, nGpus=n_gpus)

    # 1) 期望表自身与配置/数据文件一致（样本事件数独立数出，防表漂移）
    sample_events = _derive_sample_events(config_name)
    assert sample_events == exp["sample_events"], (
        f"sample_events 与期望表不一致: derived={sample_events} "
        f"expected={exp['sample_events']} | {ctx}"
    )

    # 2) 模型维度来自公共 getter
    actual_model = {
        "n_amplitudes": int(len(ana.getAmplitudeNames())),
        "n_polarizations": int(ana.getNPolarizations()),
        "n_vector": int(ana.getNVector()),
        "n_free_theta": int(ana.getNFreeTheta()),
        "n_params": int(ana.getNParams()),
        "sl_vectors": [int(x) for x in ana.getSLVectors().tolist()],
    }
    assert actual_model == exp["model"], (
        f"模型维度与期望表不一致: actual={actual_model} expected={exp['model']} | {ctx}"
    )

    # 3) free block 逐字段比对（nEv 单独按 nGpus 派生校验）
    blocks = ana.getFreeBlockInfo()
    exp_blocks = exp["free_blocks"]
    assert len(blocks) == len(exp_blocks), (
        f"free block 数不匹配: actual={len(blocks)} expected={len(exp_blocks)} "
        f"(actual={blocks!r}) | {ctx}"
    )
    expected_gpu0_ev = _expected_gpu0_events(sample_events, n_gpus)
    for idx, (got, expected) in enumerate(zip(blocks, exp_blocks)):
        bctx = {**ctx, "block": idx, "cas_idx": expected.get("cas_idx"), "site": expected.get("site")}
        for field in _BLOCK_FIELDS:
            if field == "nEv":
                continue
            _assert_numeric_or_equal(field, got.get(field), expected[field], ctx=bctx)
        actual_nev = int(got.get("nEv", -1))
        assert actual_nev == expected_gpu0_ev, (
            f"block[{idx}].nEv 与预期的 GPU0 resident 事件数不一致: "
            f"actual={actual_nev} expected={expected_gpu0_ev} (nGpus={n_gpus}, "
            f"sample_events={sample_events}) | {bctx}"
        )
        # 结构不变量：free block 非退化
        assert actual_nev > 0, f"block[{idx}] nEv={actual_nev} 非正 | {bctx}"
        assert int(got.get("nSL", 0)) > 0, f"block[{idx}] nSL={got.get('nSL')} 非正 | {bctx}"
        assert int(got.get("nPolar", 0)) == actual_model["n_polarizations"], (
            f"block[{idx}] nPolar 与模型不一致: {got.get('nPolar')} vs "
            f"{actual_model['n_polarizations']} | {bctx}"
        )
        assert int(got.get("nSigma", 0)) >= 1, f"block[{idx}] nSigma 非正 | {bctx}"
        assert int(got.get("nNodes", 0)) > 0, f"block[{idx}] nNodes 非正 | {bctx}"

    # 4) 跨 block 的结构不变量 / 防退化
    if exp_blocks:
        n_sl_sum = sum(int(b["nSL"]) for b in blocks)
        assert n_sl_sum <= actual_model["n_amplitudes"], (
            f"ΣnSL={n_sl_sum} 超过 n_amplitudes={actual_model['n_amplitudes']} | {ctx}"
        )
        slots = [s for b in blocks for s in b["slot_names"]]
        assert len(slots) == actual_model["n_free_theta"], (
            f"Σ|slot_names|={len(slots)} 应等于 n_free_theta="
            f"{actual_model['n_free_theta']} | {ctx}"
        )
        assert len(slots) == len(set(slots)), f"slot_names 重复: {slots} | {ctx}"
        for b in blocks:
            assert len(b["slot_names"]) > 0, f"free block 无自由参数名: {b} | {ctx}"
            assert len(b["all_params"]) == len(b["slot_names"]), (
                f"all_params={b['all_params']} 与 slot_names={b['slot_names']} 长度不一致 | {ctx}"
            )
            for name in b["slot_names"]:
                assert name.endswith(("_mass", "_width")), (
                    f"自由参数名不符合 <res>_mass/_width: {name!r} | {ctx}"
                )
        sites = [(int(b["cas_idx"]), int(b["site"])) for b in blocks]
        assert len(sites) == len(set(sites)), f"(cas_idx, site) 重复: {sites} | {ctx}"
        if config_name in ("eff2", "with_trans", "ident4"):
            assert len(blocks) > 1, (
                f"{config_name} 有多个自由共振态/链，free block 退化成单 block: {blocks!r} | {ctx}"
            )
        # 大配置非单 block 退化：至少一个 block 的 (nSL*nEv) 超过一个 blockDim(256)。
        products = [int(b["nSL"]) * int(b["nEv"]) for b in blocks]
        assert max(products) > 256, (
            f"所有 free block 的 nSL*nEv 都 <= 256（单 block 退化？）: {products} | {ctx}"
        )
    else:
        # hess_mult：所有共振参数固定 → 不应暴露 free block；模型仍非空。
        assert config_name == "hess_mult", f"非预期空 free block: {config_name} | {ctx}"
        assert actual_model["n_free_theta"] == 0, f"空 free block 但 nTheta>0 | {ctx}"
        assert actual_model["n_amplitudes"] > 0 and actual_model["n_polarizations"] > 0, (
            f"空 free block 且模型退化: {actual_model} | {ctx}"
        )
        assert len(actual_model["sl_vectors"]) > 0, f"SL vectors 为空 | {ctx}"


@pytest.mark.parametrize("config_name", STRUCTURE_CONFIGS)
def test_launch_shape_estimate_from_source_formula(
    config_name, analysis_cache, structure_baseline
):
    """launch 形状按源码公式推导并与 getFreeBlockInfo 对账（**非 profiler 实测**）。

    公式来源：``src/amplitude/AmpGen.cu``（也见 ``benchmark_baseline._amp_launch_estimate``）：
    ``blockDim=256``、``gridDim=ceil(nSL*nEv/256)``、``polMode`` 按 ``nPolar`` 分档
    (A256/A512/A1024/B16)。这里只验证"公式—元数据"一致、不退化；真实 launch 需
    GPU host 的 ``ncu/nsys`` 核验（未在本测试中测量）。
    """
    ana = analysis_cache.get(config_name)
    exp = structure_baseline["configs"][config_name]
    rules = structure_baseline["launch_rules"]
    n_gpus = int(ana.getNDevices())
    ctx = _context(config_name, nGpus=n_gpus)

    assert rules["measured_by_profiler"] is False, "launch_estimate 不得声称为 profiler 实测"
    block_dim = int(rules["block_dim"])
    assert block_dim == 256, f"源码公式 blockDim 应为 256，期望表给 {block_dim} | {ctx}"

    sample_events = _derive_sample_events(config_name)
    expected_nev = _expected_gpu0_events(sample_events, n_gpus)
    blocks = ana.getFreeBlockInfo()
    exp_blocks = exp["free_blocks"]
    assert len(blocks) == len(exp_blocks), (
        f"free block 数与期望表不一致: {len(blocks)} vs {len(exp_blocks)} | {ctx}"
    )

    derived_rows = []
    for idx, (b, eb) in enumerate(zip(blocks, exp_blocks)):
        nsl = int(b["nSL"])
        nev = int(b["nEv"])
        npol = int(b["nPolar"])
        assert nsl == int(eb["nSL"]) and npol == int(eb["nPolar"]), (
            f"block[{idx}] nSL/nPolar 与期望表不一致 | {ctx}"
        )
        grid = (nsl * nev + block_dim - 1) // block_dim if nsl * nev > 0 else 0
        expected_grid = (int(eb["nSL"]) * expected_nev + block_dim - 1) // block_dim
        assert grid == expected_grid, (
            f"block[{idx}] 推导 gridDim={grid} != ceil(nSL*nEv/256)={expected_grid} "
            f"(nSL={nsl}, nEv={nev}, expected_nEv={expected_nev}) | {ctx}"
        )
        pol_mode = _pol_mode_from_rules(npol, rules["pol_mode_buckets"])
        exp_pol = _pol_mode_from_rules(int(eb["nPolar"]), rules["pol_mode_buckets"])
        assert pol_mode == exp_pol, (
            f"block[{idx}] polMode={pol_mode} 与期望 {exp_pol} 不一致 | {ctx}"
        )
        derived_rows.append(
            {
                "cas_idx": int(b["cas_idx"]),
                "site": int(b["site"]),
                "derived_block_dim": block_dim,
                "derived_grid_dim": grid,
                "derived_pol_mode": pol_mode,
            }
        )
        # 每个有事件的 free block 都应落到非退化 grid（大配置不是单 block 串行）。
        assert grid >= 1, f"block[{idx}] gridDim={grid} 非正 | {ctx}"

    # CPU（nGpus=1）快照应与期望表记录逐项一致；多卡时 nEv 减半，grid 按派生值校验。
    if n_gpus == 1:
        stored = exp["launch_estimate"]["per_block"]
        assert derived_rows == stored, (
            f"launch 推导与期望表不一致: derived={derived_rows} stored={stored} | {ctx}"
        )
    if blocks:
        assert max(r["derived_grid_dim"] for r in derived_rows) > 1, (
            f"所有 block gridDim<=1（单 block 串行退化？）: {derived_rows} | {ctx}"
        )
    else:
        assert derived_rows == [], f"无 free block 时不应有 launch 推导行: {derived_rows} | {ctx}"


# ---------------------------------------------------------------------------
# 判据 2：kernel 资源合同交叉检查（完整解析/阈值在 contracts/test_kernel_resources.py）
# ---------------------------------------------------------------------------
def _parse_cuobjdump_res_usage(text: str) -> dict[str, dict[str, int]]:
    """解析 ``cuobjdump -res-usage`` 的 Function → REG/STACK/SHARED。

    多 arch fatbin 同名函数可能出现多次：逐字段取最大值（最坏情况，与
    ``contracts/test_kernel_resources.py`` 口径一致）。
    """
    parsed: dict[str, dict[str, int]] = {}
    cur = None
    fn_re = re.compile(r"^\s*Function\s+(\S+):\s*$")
    res_re = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)")
    for line in text.splitlines():
        m = fn_re.match(line)
        if m:
            cur = m.group(1)
            continue
        m = res_re.search(line)
        if m and cur is not None:
            rec = {
                "reg": int(m.group(1)),
                "stack": int(m.group(2)),
                "shared": int(m.group(3)),
            }
            if cur in parsed:
                rec = {k: max(parsed[cur][k], rec[k]) for k in rec}
            parsed[cur] = rec
            cur = None
    return parsed


@pytest.mark.cuda_artifact
def test_kernel_resource_baseline_crosscheck():
    """交叉检查 kernel 资源基线是否与当前 ``_cuda.so`` 一致（不重复 contracts 阈值逻辑）。

    完整解析/STACK/REG/SMEM/MAX_THREADS 阈值断言归
    ``tests/contracts/test_kernel_resources.py``；本文件只做：
    ① schema/阈值余量自洽；② ``cuobjdump -res-usage`` 重解析，检测 baseline 是否 stale；
    ③ 热 kernel 家族实测不超 baseline 上限；④ 复核 50/200/1000 分波 ×
    N_PAIRS 桶（15 个 ``computeModWithInterference`` 实例）与热 kernel 家族
    资源没漂移。环境不满足（纯 CPU 构建）显式 skip；跨架构构建只做阈值检查。
    """
    baseline_path = BASELINES_DIR / "kernel_resources_baseline.json"
    if not baseline_path.exists():
        pytest.skip(
            "kernel 资源基线 tests/baselines/kernel_resources_baseline.json 尚未生成"
            "（由 tests/contracts/test_kernel_resources.py 维护；本文件只做交叉检查）"
        )
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data.get("schema_version") == 1, f"kernel baseline schema 不支持: {data.get('schema_version')}"
    assert data.get("artifact") == "ctpwa/_cuda.so"

    so = REPO_ROOT / "ctpwa" / "_cuda.so"
    cuobjdump = shutil.which("cuobjdump")
    if not so.exists() or cuobjdump is None:
        pytest.skip(
            "cuda_artifact: 需要 ctpwa/_cuda.so 与 cuobjdump 才能交叉检查 kernel 资源基线"
            f"（so={so.exists()}, cuobjdump={cuobjdump}；纯 CPU 构建由 contracts 合同覆盖）"
        )

    # ① schema / 阈值余量自洽
    cm = data["compute_mod_with_interference"]
    instances = cm["instances"]
    assert instances, "kernel baseline 缺少 computeModWithInterference instances"
    for key, inst in instances.items():
        for field in ("stack", "reg", "shared"):
            assert field in inst, f"instances[{key}] 缺少实测字段 {field}"
            assert isinstance(inst[field], int) and inst[field] >= 0
        for meas, lim in (("stack", "stack_max"), ("reg", "reg_max"), ("shared", "shared_max")):
            assert lim in inst, f"instances[{key}] 缺少阈值字段 {lim}"
            assert int(inst[meas]) <= int(inst[lim]), (
                f"kernel baseline 自身不自洽: instances[{key}].{meas}={inst[meas]} "
                f"> {lim}={inst[lim]}"
            )
    hot = data["hot_kernels"]
    assert hot, "kernel baseline 缺少 hot_kernels"
    for fam, rec in hot.items():
        for meas, lim in (
            ("max_stack", "stack_max"),
            ("max_reg", "reg_max"),
            ("max_shared", "shared_max"),
        ):
            assert meas in rec["measured"] and lim in rec["limits"], (
                f"hot_kernels[{fam}] 缺少 {meas}/{lim}"
            )
            assert int(rec["measured"][meas]) <= int(rec["limits"][lim]), (
                f"kernel baseline 自身不自洽: hot_kernels[{fam}].{meas}="
                f"{rec['measured'][meas]} > {lim}={rec['limits'][lim]}"
            )

    # ② 重解析当前 _cuda.so，检测 stale baseline
    proc = subprocess.run(
        [cuobjdump, "-res-usage", str(so)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    parsed = _parse_cuobjdump_res_usage(proc.stdout)
    assert parsed, "无法从 cuobjdump -res-usage 解析到任何 kernel"
    arches = set(re.findall(r"^arch = (sm_\d+)\s*$", proc.stdout, re.M))
    base_arch = data.get("generated_from_arch")
    # 同一架构（本机 sm_120 构建）做严格 stale 比对；在别的架构（如 A100 sm_80）
    # 重编时编译器资源数值本就不同，只校验"当前值 <= baseline 阈值"；
    # 完整阈值合同仍由 contracts/test_kernel_resources.py 负责。
    same_arch = bool(base_arch) and arches == {base_arch}

    mod_now: dict[str, dict[str, int]] = {}
    for name, res in parsed.items():
        m = re.search(r"computeModWithInterferenceILi(\d+)ELi(\d+)E", name)
        if m:
            mod_now[f"{int(m.group(1))},{int(m.group(2))}"] = res
    if same_arch:
        assert set(mod_now) == set(instances), (
            "computeModWithInterference 桶集合与 baseline 不一致（baseline stale？）: "
            f"now={sorted(mod_now)} baseline={sorted(instances)}"
        )
        stale = []
        for key, base_rec in instances.items():
            now_rec = mod_now[key]
            for field in ("stack", "reg", "shared"):
                if int(now_rec[field]) != int(base_rec[field]):
                    stale.append(
                        f"instances[{key}].{field}: baseline={base_rec[field]} now={now_rec[field]}"
                    )
        assert not stale, (
            "kernel_resources_baseline.json 与当前 ctpwa/_cuda.so 不一致（stale baseline）: "
            + "; ".join(stale)
        )
    else:
        over = []
        for key, base_rec in instances.items():
            now_rec = mod_now.get(key)
            if now_rec is None:
                continue
            for meas, lim in (
                ("stack", "stack_max"),
                ("reg", "reg_max"),
                ("shared", "shared_max"),
            ):
                if int(now_rec[meas]) > int(base_rec[lim]):
                    over.append(
                        f"instances[{key}].{meas}={now_rec[meas]} > {lim}={base_rec[lim]}"
                    )
        assert not over, (
            f"computeModWithInterference 超过 baseline 阈值（arch={sorted(arches)}, "
            f"baseline_arch={base_arch}）: " + "; ".join(over)
        )
        print(
            f"[perf] kernel crosscheck: arch={sorted(arches)} != baseline_arch={base_arch}; "
            "跳过 stale 严格比对，仅校验基线阈值"
        )

    # ③ 热 kernel 家族：当前实测必须与 baseline 记录一致且不超上限（stale + 余量）。
    for fam, rec in hot.items():
        pattern = rec.get("pattern", fam)
        matched = [r for name, r in parsed.items() if pattern in name]
        assert matched, f"hot_kernels[{fam}] pattern={pattern!r} 在当前 _cuda.so 中无匹配"
        now_max = {
            "count": len(matched),
            "max_stack": max(r["stack"] for r in matched),
            "max_reg": max(r["reg"] for r in matched),
            "max_shared": max(r["shared"] for r in matched),
        }
        exp = rec["measured"]
        if same_arch:
            diff = {
                k: (now_max[k], exp.get(k))
                for k in ("count", "max_stack", "max_reg", "max_shared")
                if exp.get(k) is not None and now_max[k] != int(exp[k])
            }
            assert not diff, (
                f"hot_kernels[{fam}] 当前 _cuda.so 资源与 baseline 不一致（stale baseline）: "
                f"diff={diff}"
            )
        over = []
        for meas, lim in (
            ("max_stack", "stack_max"),
            ("max_reg", "reg_max"),
            ("max_shared", "shared_max"),
        ):
            if now_max[meas] > int(rec["limits"][lim]):
                over.append(f"{meas}={now_max[meas]} > {lim}={rec['limits'][lim]}")
        assert not over, f"hot_kernels[{fam}] 超过 baseline 上限: {'; '.join(over)}"


# ---------------------------------------------------------------------------
# 判据 3：事件边界、分配与缩放
# ---------------------------------------------------------------------------
def test_get_intensity_event_boundaries_prefix_and_tail(analysis_cache):
    """getIntensity 事件边界：有限、非负、前缀一致、尾块无漏、跨 batch cap 正确。

    覆盖 warp(32)/block(256) 边界与大 N（65535/70000 超出 simple 的 batch API cap）。
    前缀 ``I[:k]`` 与独立小 N 调用、尾块 ``I[-t:]`` 与独立小批调用逐值一致。
    """
    config_name = "simple"
    ana = analysis_cache.get(config_name)
    dev = _device_for_backend()
    p = make_params(ana, dev)
    ctx = _context(config_name, boundary_ns=list(EVENT_BOUNDARY_NS))

    for n in EVENT_BOUNDARY_NS:
        ev = _phsp_events(n)
        I = ana.getIntensity(ev, p)
        nctx = {**ctx, "N": n}
        assert tuple(I.shape) == (n,), (
            f"getIntensity 返回形状错误: N={n} shape={tuple(I.shape)} device={I.device} | {nctx}"
        )
        assert I.device.type == "cpu", f"getIntensity 输出应在 CPU: {I.device} | {nctx}"
        assert I.dtype == torch.float64, f"getIntensity 输出应为 float64: {I.dtype} | {nctx}"
        assert_finite(I, name=f"getIntensity(N={n})", context=nctx)
        if n == 0:
            continue
        # 光强物理上非负（允许极小浮点负噪声）
        assert float(I.min()) >= -1e-12, (
            f"getIntensity 出现负值: min={float(I.min()):.3e} N={n} | {nctx}"
        )
        # 前缀一致：与大 N 无关的独立小批调用逐值一致。
        k = min(n, 257)
        ref_prefix = ana.getIntensity(ev[:k].contiguous(), p)
        assert_close(
            I[:k],
            ref_prefix,
            rtol=PREFIX_RTOL,
            atol=PREFIX_ATOL,
            name=f"getIntensity 前缀一致性 N={n} k={k}",
            context=nctx,
        )
        # 尾块无漏：最后 t 个事件与独立尾批调用一致（抓 offset/漏尾/错位）。
        t = min(n, 33)
        ref_tail = ana.getIntensity(ev[-t:].contiguous(), p)
        assert_close(
            I[-t:],
            ref_tail,
            rtol=PREFIX_RTOL,
            atol=PREFIX_ATOL,
            name=f"getIntensity 尾块一致性 N={n} t={t}",
            context=nctx,
        )


def test_get_intensity_scaling_band(analysis_cache, perf_results):
    """getIntensity 1k→10k 墙钟比落在宽松带 [0.2, 30]（只抓 O(N²)/严重串行化）。

    高负载/环境不满足记 NOT_EVALUATED（不算 PASS）；环境满足但比例越界时重试一次，
    仍越界则失败（信息含 backend/config/阈值/实测）。
    """
    ana = analysis_cache.get("simple")
    dev = _device_for_backend()
    p = make_params(ana, dev)
    backend = _backend()
    ctx = _context("simple", n_1k=1024, n_10k=10240, band=[SCALE_RATIO_MIN, SCALE_RATIO_MAX])

    ok, reason = perf_support.environment_check(dev)
    if not ok:
        entry = perf_support.evaluate(
            "scaling/getIntensity_1k_10k",
            {},
            backend=backend,
            env_ok=False,
            env_reason=reason,
        )
        entry["config"] = "simple"
        entry["limits_ms"] = {"ratio_min": SCALE_RATIO_MIN, "ratio_max": SCALE_RATIO_MAX}
        perf_results.append(entry)
        perf_support.enforce(entry)

    ev1k = _phsp_events(1024)
    ev10k = _phsp_events(10240)
    last = {"ratio": float("nan"), "m1": {}, "m10": {}}
    attempts = []
    for attempt in range(2):
        m1 = perf_support.measure(lambda: ana.getIntensity(ev1k, p), warmup=2, repeats=3, device=dev)
        m10 = perf_support.measure(lambda: ana.getIntensity(ev10k, p), warmup=2, repeats=3, device=dev)
        ratio = float(m10["median_ms"]) / max(float(m1["median_ms"]), 1e-6)
        attempts.append({"ratio": ratio, "1k_ms": m1["median_ms"], "10k_ms": m10["median_ms"]})
        last = {"ratio": ratio, "m1": m1, "m10": m10}
        if SCALE_RATIO_MIN <= ratio <= SCALE_RATIO_MAX:
            break

    ok_after, reason_after = perf_support.environment_check(dev)
    entry = {
        "name": "scaling/getIntensity_1k_10k",
        "backend": backend,
        "baseline_key": perf_support.baseline_key(),
        "strict": perf_support.strict_enabled(),
        "config": "simple",
        "metrics_ms": {
            "getIntensity_1k_ms": float(last["m1"]["median_ms"]),
            "getIntensity_10k_ms": float(last["m10"]["median_ms"]),
            "ratio_10k_over_1k": float(last["ratio"]),
        },
        "limits_ms": {
            "ratio_min": SCALE_RATIO_MIN,
            "ratio_max": SCALE_RATIO_MAX,
        },
        "samples": {
            "1k": last["m1"].get("samples_ms"),
            "10k": last["m10"].get("samples_ms"),
            "attempts": attempts,
        },
        "notes": [
            f"threads: torch={torch.get_num_threads()}, OMP={os.environ.get('OMP_NUM_THREADS')}",
            f"torch_allocator_peak_bytes="
            f"{torch.cuda.max_memory_allocated(dev) if _is_cuda_device(dev) else None}",
        ],
        "env_ok": bool(ok_after),
        "env_reason": reason_after,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if not ok_after:
        entry["status"] = perf_support.STATUS_NOT_EVALUATED
        entry["reason"] = (
            f"测量后环境不满足: {reason_after} (ratio={last['ratio']:.2f})"
        )
    elif SCALE_RATIO_MIN <= last["ratio"] <= SCALE_RATIO_MAX:
        entry["status"] = perf_support.STATUS_PASS
        entry["reason"] = f"ratio={last['ratio']:.2f} in [{SCALE_RATIO_MIN}, {SCALE_RATIO_MAX}]"
    else:
        entry["status"] = perf_support.STATUS_FAIL
        entry["reason"] = (
            f"getIntensity 缩放比越界: ratio(10k/1k)={last['ratio']:.2f} "
            f"not in [{SCALE_RATIO_MIN}, {SCALE_RATIO_MAX}] "
            f"(1k={last['m1']['median_ms']:.3f}ms, 10k={last['m10']['median_ms']:.3f}ms)"
        )
    perf_results.append(entry)
    if entry["status"] == perf_support.STATUS_NOT_EVALUATED:
        perf_support.enforce(entry)
    # FAIL 由 enforce() 抛出 AssertionError（含阈值/实测）；PASS 正常返回。
    perf_support.enforce(entry)


@pytest.mark.internal
def test_get_intensity_allocation_accounts(analysis_cache):
    """分配/显存两套账户：CPU AllocLedger 与 CUDA Torch allocator/native region 分开。

    - CPU：``_alloc_ledger`` 真实分配台账（internal）：N=10k→70k 峰值应贴 batch cap、
      符合 ``batch_api_cache`` 计划、不随事件数线性增长；连续两次调用 live 稳定（无泄漏）。
    - CUDA：``torch.cuda.memory_allocated/max_memory_allocated`` 单列 Torch allocator 账户
      （getIntensity 输出 CPU，Torch 侧不应增长）；CTPWA 原生缓冲走 ``_memory_ledger``
      的 ``batch_api_cache`` region 对账，并检查连续两次调用的 raw free 显存不下降。
    """
    ana = analysis_cache.get("simple")
    dev = _device_for_backend()
    use_cuda = _is_cuda_device(dev)
    p = make_params(ana, dev)
    ctx = _context("simple")
    plan = fit_plan(ana)
    planned = int(region_bytes(plan, "batch_api_cache"))
    cap = int(plan["batchApiMaxEvents"])
    assert cap > 0, f"batchApiMaxEvents 非正: {cap} | {ctx}"

    # warm 小批：懒建 batch API 上下文（不计入下面的测量窗口）
    ev64 = _phsp_events(64)
    ana.getIntensity(ev64, p)

    if not use_cuda:
        # CPU 构建（含"CPU 构建 + 机器有卡"）走真实 AllocLedger 账户。
        ev10k = _phsp_events(10000)
        ev70k = _phsp_events(70000)
        try:
            ledger_reset()
            I10 = ana.getIntensity(ev10k, p)
            s10 = alloc_ledger()

            ledger_reset()
            I70a = ana.getIntensity(ev70k, p)
            s70a = alloc_ledger()

            ledger_reset()
            I70b = ana.getIntensity(ev70k, p)
            s70b = alloc_ledger()
        finally:
            ledger_disable()

        for name, I, n in (("N=10k", I10, 10000), ("N=70k", I70a, 70000), ("N=70k#2", I70b, 70000)):
            assert tuple(I.shape) == (n,), f"{name} shape={tuple(I.shape)} | {ctx}"
            assert_finite(I, name=f"getIntensity({name})", context=ctx)
        assert s10["peak_live_bytes"] > 0, f"N=10k 未产生真实 CTPWA 分配: {s10} | {ctx}"
        assert s70a["peak_live_bytes"] > 0, f"N=70k 未产生真实 CTPWA 分配: {s70a} | {ctx}"
        # 峰值符合 batch_api_cache 计划预算
        assert s70a["peak_live_bytes"] <= planned, (
            f"getIntensity(70000) 真实峰值超过 batch_api_cache 计划: "
            f"peak={s70a['peak_live_bytes']} planned={planned} cap={cap} | {ctx}"
        )
        # 峰值随 chunk 上限而非 N 增长：N=70k 峰值不应是 N=10k 的数倍（O(N) 约 7×）。
        assert s70a["peak_live_bytes"] <= 3 * max(s10["peak_live_bytes"], 1), (
            f"getIntensity(70000) 峰值疑似随 N 线性增长: "
            f"peak_10k={s10['peak_live_bytes']} peak_70k={s70a['peak_live_bytes']} | {ctx}"
        )
        # 分配次数：70k = 7 个 chunk，分配次数按块数增长而非按事件数；O(N) 每事件分配会爆。
        assert s70a["total_allocs"] <= 10 * max(int(s10["total_allocs"]), 1) + 8, (
            f"getIntensity(70000) 分配次数异常（疑似按事件分配）: "
            f"allocs_10k={s10['total_allocs']} allocs_70k={s70a['total_allocs']} | {ctx}"
        )
        # 连续两次同 N：live 稳定（不累积=无泄漏）
        assert s70b["live_count"] == s70a["live_count"] and s70b["live_bytes"] == s70a["live_bytes"], (
            f"重复 getIntensity(70000) 后 live 增长: "
            f"call1=({s70a['live_count']},{s70a['live_bytes']}) "
            f"call2=({s70b['live_count']},{s70b['live_bytes']}) | {ctx}"
        )
        print(
            f"[perf] alloc CPU simple: cap={cap} planned={planned} "
            f"peak10k={s10['peak_live_bytes']} peak70k={s70a['peak_live_bytes']} "
            f"allocs=({s10['total_allocs']},{s70a['total_allocs']})"
        )
    else:
        # 仅当 dev 实际是 CUDA 设备（dev.type=="cuda" 且 CUDA 可用）才调用
        # torch.cuda.memory_* / synchronize / mem_get_info。
        ev70k = _phsp_events(70000)
        torch.cuda.synchronize(dev)
        # ---- 账户 1：Torch allocator（单独记账，不能代表 CTPWA 原生显存）----
        torch.cuda.reset_peak_memory_stats(dev)
        alloc_before = int(torch.cuda.memory_allocated(dev))
        I1 = ana.getIntensity(ev70k, p)
        torch.cuda.synchronize(dev)
        alloc_after1 = int(torch.cuda.memory_allocated(dev))
        torch_peak = int(torch.cuda.max_memory_allocated(dev))
        free_after1, _ = torch.cuda.mem_get_info(dev)
        # 连续第二次调用：检查无 per-call 泄漏（raw free 显存不持续下降）
        I2 = ana.getIntensity(ev70k, p)
        torch.cuda.synchronize(dev)
        alloc_after2 = int(torch.cuda.memory_allocated(dev))
        free_after2, _ = torch.cuda.mem_get_info(dev)

        for name, I in (("N=70k#1", I1), ("N=70k#2", I2)):
            assert tuple(I.shape) == (70000,), f"{name} shape={tuple(I.shape)} | {ctx}"
            assert_finite(I, name=f"getIntensity({name})", context=ctx)

        torch_delta = alloc_after1 - alloc_before
        torch_peak_delta = torch_peak - alloc_before
        alloc_tol = 16 * 1024**2
        assert torch_delta <= alloc_tol and alloc_after2 - alloc_before <= alloc_tol, (
            f"getIntensity 应返回 CPU 张量、Torch CUDA allocator 增量应受控（<=16MiB）: "
            f"before={alloc_before} after1={alloc_after1} after2={alloc_after2} | {ctx}"
        )
        assert torch_peak_delta <= 64 * 1024**2, (
            f"Torch allocator 峰值增量异常: delta={torch_peak_delta} > 64MiB | {ctx}"
        )
        assert free_after2 >= free_after1 - 8 * 1024**2, (
            f"重复 getIntensity(70000) 后 raw GPU free 显存持续下降（疑似泄漏）: "
            f"free_after1={free_after1} free_after2={free_after2} | {ctx}"
        )
        # ---- 账户 2：CTPWA 原生 region 账本（batch_api_cache 固定在 device 0）----
        rows, ledger = ledger_rows(ana)
        assert len(ledger["rows"]) == 19 * int(plan["nGpus"]), (
            f"memory ledger rows={len(ledger['rows'])} != 19*nGpus | {ctx}"
        )
        r0 = rows[(0, "batch_api_cache")]
        assert r0["recorded"] is True and 0 < r0["actual"] <= planned, (
            f"native batch_api_cache 账本异常: actual={r0['actual']} planned={planned} "
            f"recorded={r0['recorded']} | {ctx}"
        )
        for g in range(1, int(plan["nGpus"])):
            rg = rows[(g, "batch_api_cache")]
            assert rg["recorded"] is True and rg["actual"] == 0, (
                f"batch_api_cache 应只在 device 0 非零: gpu={g} actual={rg['actual']} | {ctx}"
            )
        print(
            f"[perf] alloc CUDA simple: native batch_api_cache actual={r0['actual']} "
            f"planned={planned}; torch_alloc_delta={torch_delta} torch_peak_delta={torch_peak_delta}"
        )


def test_generate_mc_event_boundaries(analysis_cache):
    """generateMC 事件边界：weighted 全集合（含 65535/70000）+ unweighted 边界子集。

    weighted = 平坦事例 + I 权重：断言形状/有限且 ``weights == getIntensity(events)``；
    unweighted 只扫 warp/block 边界子集（拒绝采样统计噪声大）；N=0 必须显式报错。
    """
    ana = analysis_cache.get("simple")
    dev = _device_for_backend()
    p = make_params(ana, dev)
    ctx = _context("simple")

    # N=0 不合法：显式错误，不能静默返回空/崩溃
    with pytest.raises((RuntimeError, ValueError), match=r"positive|n must be"):
        ana.generateMC(0, p, seed=11, mode="weighted", batch=64)

    for n in EVENT_BOUNDARY_NS:
        if n == 0:
            continue
        nctx = {**ctx, "N": n, "mode": "weighted"}
        res = ana.generateMC(n, p, seed=11, mode="weighted", batch=4096)
        ev = res["events"]
        w = res["weights"]
        assert tuple(ev.shape) == (n, 3, 4), (
            f"generateMC weighted events shape={tuple(ev.shape)} != ({n},3,4) | {nctx}"
        )
        assert ev.dtype == torch.float64, f"events dtype={ev.dtype} | {nctx}"
        assert tuple(w.shape) == (n,), f"weights shape={tuple(w.shape)} != ({n},) | {nctx}"
        assert_finite(ev, name=f"generateMC weighted events N={n}", context=nctx)
        assert_finite(w, name=f"generateMC weighted weights N={n}", context=nctx)
        I = ana.getIntensity(ev.detach().to("cpu", torch.float64).contiguous(), p)
        assert_close(
            w.detach().cpu(),
            I,
            rtol=GENMC_W_RTOL,
            atol=GENMC_W_ATOL,
            name=f"generateMC weighted weights == getIntensity(events) N={n}",
            context=nctx,
        )
        assert int(res.get("stats", {}).get("n_events", n)) == n, (
            f"generateMC stats n_events 异常: {res.get('stats')} | {nctx}"
        )

    for n in UNWEIGHTED_GENMC_NS:
        nctx = {**ctx, "N": n, "mode": "unweighted"}
        res = ana.generateMC(n, p, seed=11, mode="unweighted", batch=256)
        ev = res["events"]
        assert tuple(ev.shape) == (n, 3, 4), (
            f"generateMC unweighted events shape={tuple(ev.shape)} != ({n},3,4) | {nctx}"
        )
        assert ev.dtype == torch.float64, f"events dtype={ev.dtype} | {nctx}"
        assert_finite(ev, name=f"generateMC unweighted events N={n}", context=nctx)
        assert int(res.get("stats", {}).get("n_events", n)) == n, (
            f"generateMC stats n_events 异常: {res.get('stats')} | {nctx}"
        )


def _write_events_dat(path: Path, n_events: int, n_final: int = 3) -> Path:
    """从 test_phsp.dat 截取前 n_events 个事件写出合法 dat 文件。"""
    lines = (DATA_DIR / "test_phsp.dat").read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[: n_events * n_final]) + "\n", encoding="utf-8")
    return path


def _boundary_mix_config(tmp_path: Path) -> Path:
    """基于 eff2 派生"事件边界混合"配置（data/phsp/bkg/phsp_truth 各自边界计数）。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = {
        key: _write_events_dat(tmp_path / f"{key}.dat", n)
        for key, n in WRITE_MIX_COUNTS.items()
    }
    text = read_config("eff2")
    for key in ("data", "phsp", "phsp_truth", "bkg"):
        pat = re.compile(rf'^(\s*{key}\s*:\s*)\[dat,\s*"[^"]+"\]$', re.M)
        m = pat.search(text)
        assert m is not None, f"eff2 配置缺少 Data.{key} 行"
        old = m.group(0)
        new = f'{m.group(1)}[dat, "{files[key]}"]'
        text = replace_exact(text, old, new, label=f"Data.{key}")
    text = absolutize_data_paths(text)
    return write_config(tmp_path / "write_boundary_mix.yml", text)


@pytest.mark.internal
def test_write_result_event_boundary_mix(tmp_path, monkeypatch):
    """writeResult 事件/尾块边界（单次构造的混合边界配置；ROOT 矩阵/积分合同）。

    覆盖：32/128/256/1024 附近的样本事件数（data=33, bkg=129, phsp=257,
    phsp_truth=1025）、``CTPWA_TRUTH_BATCH=128``（1025 = 8*128 + 1 尾块）、
    ``CTPWA_WR_BATCH=128``（257 = 2*128 + 1 输出分块尾）。多卡时 1 事件尾块
    对应 ``active_gpus<cap`` 路径。

    注：分波/导出对数桶边界（50/200/1000 分波、``N_PAIRS`` 0/32/128/512/2048）
    由 ``tests/baselines/kernel_resources_baseline.json`` 的 15 个
    ``computeModWithInterference`` 实例 + ``contracts/test_kernel_resources.py``
    的 STACK 规则覆盖，本文件在 kernel 交叉检查中复核该基线，不再为每个分波桶
    构造真实配置（init 成本高且运行期仍落到同一 STACK 约束）。
    """
    pytest.importorskip("uproot")
    cfg = _boundary_mix_config(tmp_path)
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", str(WRITE_MIX_TRUTH_BATCH))
    monkeypatch.setenv("CTPWA_WR_BATCH", str(WRITE_MIX_WR_BATCH))

    dev = _device_for_backend()
    ana = ctpwa.analysis(str(cfg))
    ctx = _context(
        str(cfg),
        nGpus=int(ana.getNDevices()),
        sample_events=dict(WRITE_MIX_COUNTS),
        truth_batch=WRITE_MIX_TRUTH_BATCH,
        wr_batch=WRITE_MIX_WR_BATCH,
    )
    try:
        plan = fit_plan(ana)
        per_gpu = plan["perGpu"]
        for key, sample_name in (("nPhsp", "phsp"), ("nData", "data"), ("nBkg", "bkg")):
            total = sum(int(g[key]) for g in per_gpu)
            assert total == WRITE_MIX_COUNTS[sample_name], (
                f"计划中 Σ{key}={total} != {sample_name} 事件数 "
                f"{WRITE_MIX_COUNTS[sample_name]} | {ctx}"
            )
        assert all(int(g["nResident"]) > 0 for g in per_gpu), (
            f"writeResult 边界配置存在空 resident 分片: {per_gpu} | {ctx}"
        )
        assert int(plan["batchScanEvents"]) == WRITE_MIX_TRUTH_BATCH, (
            f"CTPWA_TRUTH_BATCH 未进入计划: batchScanEvents={plan['batchScanEvents']} | {ctx}"
        )
        assert int(plan["writeResultBatchEvents"]) == WRITE_MIX_WR_BATCH, (
            f"CTPWA_WR_BATCH 未进入计划: writeResultBatchEvents="
            f"{plan['writeResultBatchEvents']} | {ctx}"
        )
        assert int(plan["writeResultBatchEvents"]) < WRITE_MIX_COUNTS["phsp"], (
            "WR_BATCH 应小于 phsp 事件数（强制出现分块尾） | "
            f"writeResultBatchEvents={plan['writeResultBatchEvents']} | {ctx}"
        )
        assert WRITE_MIX_COUNTS["phsp_truth"] % WRITE_MIX_TRUTH_BATCH == 1, (
            "配置应让 truth 出现 1 事件尾块（多卡时 active_gpus<cap） | "
            f"truth={WRITE_MIX_COUNTS['phsp_truth']} batch={WRITE_MIX_TRUTH_BATCH} | {ctx}"
        )
        p = make_params(ana, dev)
        H = torch.eye(int(p.numel()), dtype=torch.float64, device=dev) * 100.0
        out = tmp_path / "write_boundary_mix.root"
        ana.writeResult(p, str(out), 0, [], H)

        assert out.exists() and out.stat().st_size > 0, f"writeResult 未写出文件 {out} | {ctx}"
        keys = root_keys(out)
        required = {
            "integrals",
            "interference_rec",
            "interference_gen",
            "interference_rec_err",
            "interference_gen_err",
        }
        assert required <= keys, (
            f"writeResult ROOT 缺少关键树: missing={sorted(required - keys)} keys={sorted(keys)} | {ctx}"
        )
        mats = read_root_matrices(out)
        integrals = mats["integrals"]
        # 样本计数：N_rec = phsp 事件数，N_gen = phsp_truth 事件数（H 仅用于误差传播）
        assert int(round(integrals["N_rec"])) == WRITE_MIX_COUNTS["phsp"], (
            f"N_rec={integrals['N_rec']} != phsp={WRITE_MIX_COUNTS['phsp']} | {ctx}"
        )
        assert int(round(integrals["N_gen"])) == WRITE_MIX_COUNTS["phsp_truth"], (
            f"N_gen={integrals['N_gen']} != phsp_truth={WRITE_MIX_COUNTS['phsp_truth']} | {ctx}"
        )
        assert int(round(integrals["npartials"])) == 2, (
            f"npartials={integrals['npartials']} != 2 (eff2) | {ctx}"
        )
        for tag in ("rec", "gen"):
            M = mats[tag]
            raw = mats[f"{tag}_raw"]
            W = integrals[f"W_{tag}"]
            nctx = {**ctx, "matrix": tag}
            assert M.shape == (2, 2), f"{tag} 矩阵 shape={M.shape} != (2,2) | {nctx}"
            assert np.isfinite(M).all(), f"{tag} 矩阵含非有限值 | {nctx}"
            assert np.isfinite(raw).all(), f"{tag} raw 矩阵含非有限值 | {nctx}"
            norm_total = float(M.diagonal().sum() + np.triu(M, 1).sum())
            raw_total = float(raw.diagonal().sum() + np.triu(raw, 1).sum())
            assert_close(
                norm_total,
                1.0,
                rtol=1e-10,
                atol=1e-10,
                name=f"{tag} 干涉矩阵闭合",
                context=nctx,
            )
            assert_close(
                raw_total,
                W,
                rtol=1e-10,
                atol=1e-10,
                name=f"{tag} raw 矩阵与 W_{tag} 一致",
                context=nctx,
            )
            err = mats[f"{tag}_err"]
            assert err.shape == (2, 2), f"{tag}_err shape={err.shape} != (2,2) | {nctx}"
            assert np.isfinite(err).all(), f"{tag}_err 含非有限值 | {nctx}"
        nll = float(ana.getNLL(p))
        assert math.isfinite(nll), f"writeResult 后 NLL 非有限: {nll} | {ctx}"
        print(
            f"[perf] writeResult boundary-mix: N_rec={integrals['N_rec']} "
            f"N_gen={integrals['N_gen']} nGpus={ctx['nGpus']}"
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 判据 4：宽松墙钟 canary（三态语义；环境不满足 → NOT_EVALUATED，不算 PASS）
# ---------------------------------------------------------------------------
def _measure_one_config(ana, config_name: str, dev) -> dict:
    """warmup 后取 median；init 已在 analysis 构造时单独记录，不计入 per-call。"""
    p = make_params(ana, dev)
    nll = perf_support.measure(
        lambda: ana.getNLL(p), warmup=TIMING_WARMUP, repeats=TIMING_REPEATS, device=dev
    )

    def grad_fn():
        q = p.detach().clone().requires_grad_(True)
        loss = ana.getNLL(q)
        return torch.autograd.grad(loss, q)[0]

    nll_grad = perf_support.measure(
        grad_fn, warmup=TIMING_WARMUP, repeats=TIMING_REPEATS, device=dev
    )
    hessian = perf_support.measure(
        lambda: ana.getHessian(p), warmup=TIMING_WARMUP, repeats=HESSIAN_REPEATS, device=dev
    )
    return {"nll_ms": nll, "nll_grad_ms": nll_grad, "hessian_ms": hessian}


@pytest.mark.parametrize("config_name", TIMING_CONFIGS)
def test_wall_clock_canary(config_name, analysis_cache, perf_results):
    """宽松墙钟 canary：only 抓量级退化；负载不满足记 NOT_EVALUATED（skip，不算 PASS）。

    三态：
      * PASS：环境满足且 NLL/grad/Hessian median 均 <= 阈值（strict 时 10×基线）；
      * FAIL：环境满足但超阈值（失败信息含 backend/config/阈值/实测）；
      * NOT_EVALUATED：负载/显存/设备不满足 → skip 且 reason 以 ``NOT_EVALUATED`` 开头。
    结果统一写 ``build/test-artifacts/perf_smoke.json``。
    """
    ana = analysis_cache.get(config_name)
    dev = _device_for_backend()
    backend = _backend()
    init_ms = float(analysis_cache.init_ms.get(config_name, float("nan")))
    ctx = _context(config_name, init_ms=round(init_ms, 3), nGpus=int(ana.getNDevices()))

    ok, reason = perf_support.environment_check(dev)
    if not ok:
        entry = perf_support.evaluate(
            f"wall_clock/{config_name}",
            {},
            backend=backend,
            env_ok=False,
            env_reason=reason,
        )
        entry["config"] = config_name
        entry["init_ms"] = init_ms
        entry["torch_num_threads"] = int(torch.get_num_threads())
        entry["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
        perf_results.append(entry)
        perf_support.enforce(entry)

    def _build_entry(measured: dict, env_ok: bool, env_reason: str) -> dict:
        e = perf_support.evaluate(
            f"wall_clock/{config_name}",
            measured,
            backend=backend,
            env_ok=bool(env_ok),
            env_reason=env_reason,
        )
        e["config"] = config_name
        e["init_ms"] = init_ms
        e["torch_num_threads"] = int(torch.get_num_threads())
        e["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
        e["samples"] = {
            metric: {k: v for k, v in val.items() if k != "device"}
            for metric, val in measured.items()
        }
        e["n_gpus"] = int(ana.getNDevices())
        e["method"] = {
            "warmup": TIMING_WARMUP,
            "nll_grad_repeats": TIMING_REPEATS,
            "hessian_repeats": HESSIAN_REPEATS,
            "init_excluded_from_per_call": True,
        }
        # 附带量级检查：Hessian / NLL 中位数比（只抓 Hessian 退化/串行化）。
        nll_med = float(measured["nll_ms"]["median_ms"])
        hess_med = float(measured["hessian_ms"]["median_ms"])
        ratio = hess_med / max(nll_med, 1e-6)
        e["derived"] = {
            "hessian_over_nll": ratio,
            "hessian_over_nll_limit": HESSIAN_OVER_NLL_MAX,
        }
        if e["status"] == perf_support.STATUS_PASS and ratio > HESSIAN_OVER_NLL_MAX:
            e["status"] = perf_support.STATUS_FAIL
            e["reason"] = (
                (e.get("reason") + "; ") if e.get("reason") else ""
            ) + (
                f"hessian/nll ratio={ratio:.1f} > {HESSIAN_OVER_NLL_MAX:g} "
                f"(nll={nll_med:.3f}ms hessian={hess_med:.3f}ms)"
            )
        return e

    # 环境满足但越界时按 guide 允许重试一次（抓瞬时负载抖动；真实退化仍失败）。
    attempts: list[dict] = []
    entry: dict = {}
    for attempt in range(2):
        measured = _measure_one_config(ana, config_name, dev)
        ok_after, reason_after = perf_support.environment_check(dev)
        entry = _build_entry(measured, ok_after, reason_after)
        attempts.append(
            {
                "status": entry["status"],
                "metrics_ms": entry["metrics_ms"],
                "derived": entry.get("derived", {}),
                "reason": entry.get("reason", ""),
            }
        )
        if entry["status"] == perf_support.STATUS_PASS or not ok_after:
            break
        # NOT_EVALUATED / FAIL 时再判断：仅当环境仍 ok 且还有重试机会才重测。
    entry["attempts"] = attempts

    perf_results.append(entry)
    # 三态转 pytest 行为：NOT_EVALUATED → skip("NOT_EVALUATED: ...")；FAIL → AssertionError。
    perf_support.enforce(entry)
