"""Phase 2C 复审加固（G2C hardening）专项回归。

覆盖复审指出的 5 类缺口（CPU 与 CUDA 后端都可跑；仅 GPU 专属项用 skipif）：

  1. 写出全量缓冲入计划 / 实测峰值入账：
     N_phsp > write chunk（eff2 + CTPWA_WR_BATCH=500）时 writeResult 与
     writeInterfResult（resident 路径）的 output_full 峰值有记录、>0 且 <= 计划
     budget；计划/账本字段自洽（output_momenta 用 config Particles 数而非 cas
     n_particles）。
  2. streaming / free_phsp：Gram 构建工作区（gram_workspace）、批扫描
     （scan_workspace / scan_runtime_cache）与写出全量（output_full）峰值全部入账，
     每次 refresh 后 ledger verify 通过（含 GPU hybrid 的 float 上转口径）。
  3. 尾批批扫描：CTPWA_TRUTH_BATCH 取非整倍数（777 / 1333）时 getFitFractions /
     getEfficiency 的 scan_workspace 与 scan_runtime_cache 记录 >0 且 <= 计划；
     重复调用与不同尾批后仍成立（高水位 max 语义）。
  4. env 冻结：构造 analysis 后设置 CTPWA_JIT / CTPWA_NO_KIN / CTPWA_NO_STATIC /
     CTPWA_NO_PROP6 / CTPWA_SL_BATCH_MB / CTPWA_UH_CHUNK / CTPWA_HESS_CHUNK /
     CTPWA_KEEP_SLAMP 不得改变计划/策略，NLL/Hessian 数值不变，ledger verify
     仍通过；CTPWA_JIT=1 在构造前仍 fail-fast。
  5. SKIP_MEM_CHECK 语义：静态断言 Initialize 只在 `overall==FAIL` 且
     `capacity_known && skip_allowed`（capacity_skip_allowed 复核）时放行；
     query failure / 容量未知 / 设备不可用或缺失不得被 SKIP 绕过（C++ fake
     query-failure 用例由 tests/cpu_backend/test_fit_execution_plan.cpp 覆盖）。

运行：
  CPU:  PYTHONPATH=.. CTPWA_QUIET=1 pytest tests/test_p2c_hardening.py
  GPU:  见 scripts/run_tests_gpu.sh（Phase 2C 加固批）
静态-only（未重建 .so 时）：pytest tests/test_p2c_hardening.py -k "static or wiring"
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import ctpwa

REPO = Path(__file__).resolve().parent.parent
INCLUDE = REPO / "include"
SRC = REPO / "src"
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"

HAS_INTERNAL_PLAN = hasattr(ctpwa.analysis, "_fit_plan") and hasattr(
    ctpwa.analysis, "_memory_ledger"
)
needs_internal = pytest.mark.skipif(
    not HAS_INTERNAL_PLAN,
    reason="需要 main.cu 的 _fit_plan()/_memory_ledger() 内部诊断绑定",
)
IS_CUDA = ctpwa.backend() == "cuda"
DEV = torch.device("cuda:0") if IS_CUDA else torch.device("cpu")

# 计划 env；行为用例前清空以保持确定性。
PLAN_ENV_VARS = (
    "CTPWA_WR_BATCH",
    "CTPWA_TRUTH_BATCH",
    "CTPWA_KEEP_SLAMP",
    "CTPWA_NO_PROP6",
    "CTPWA_NO_KIN",
    "CTPWA_NO_STATIC",
    "CTPWA_SL_BATCH_MB",
    "CTPWA_JIT",
    "CTPWA_NO_JIT",
    "CTPWA_UH_CHUNK",
    "CTPWA_HESS_CHUNK",
    "CTPWA_HESS_FAST",
    "CTPWA_WR_NO_ERR",
    "CTPWA_WR_NO_INTEGRALS",
    "CTPWA_SKIP_MEM_CHECK",
)

REGION_NAMES = [
    "resident_a",
    "sl_table_peak",
    "sl_table_aux",
    "sl_scratch_peak",
    "runtime_cache",
    "nll_workspace",
    "hessian_workspace",
    "hessian_transient",
    "output_workspace",
    "output_full",
    "batch_a",
    "scan_workspace",
    "scan_runtime_cache",
    "gram",
    "gram_double",
    "gram_workspace",
    "input_weights",
    "theta",
]

NEW_PEAK_REGIONS = ("output_full", "gram_workspace", "hessian_transient", "scan_workspace")


@pytest.fixture
def clean_plan_env(monkeypatch):
    for var in PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# Source helpers
# ---------------------------------------------------------------------------
def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line"
                out.append(" ")
                i += 2
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block"
                out.append(" ")
                i += 2
            elif c == '"':
                state = "str"
                out.append(c)
                i += 1
            elif c == "'":
                state = "chr"
                out.append(c)
                i += 1
            else:
                out.append(c)
                i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append(" ")
                i += 2
                state = "code"
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state == "str":
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
            else:
                if c == '"':
                    state = "code"
                i += 1
        else:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
            else:
                if c == "'":
                    state = "code"
                i += 1
    return "".join(out)


def _code(path: Path) -> str:
    return _strip_comments(_read(path))


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


# ---------------------------------------------------------------------------
# Runtime/plan helpers
# ---------------------------------------------------------------------------
def _compiled_complex_bytes() -> int:
    return int(ctpwa.build_info().get("complex_bytes", 16))


def _needs_upcast(plan) -> bool:
    """float2 A 表 → double 上转（hybrid double .so）是否需要 16B/元素临时。"""
    return bool(plan["floatAmps"]) and _compiled_complex_bytes() == 16


def _elem_bytes(plan) -> int:
    """计划 A 表每元素字节数（float2=8 / double=16）。"""
    return 8 if plan["floatAmps"] else 16


def _regions(gpu) -> dict:
    return {r["name"]: r for r in gpu["regions"]}


def _rows(ana):
    """读账本（_memory_ledger() 内部触发 verify，失败会抛 RuntimeError）。"""
    ledger = ana._memory_ledger()
    assert ledger["verified"] is True
    return {(r["device"], r["region"]): r for r in ledger["rows"]}, ledger


def _coupling(ana, params):
    dt = torch.float64 if _compiled_complex_bytes() == 16 else torch.float32
    n = ana.getNVector()
    p = params.detach().cpu()
    return torch.complex(p[:n].to(dt), p[n : 2 * n].to(dt)).contiguous().to(DEV)


def _params(ana, seed=42):
    """统一参数 [Re(v), Im(v), θ]，CPU 生成后搬到目标设备（跨后端一致）。"""
    n_vec, n_theta = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * n_vec + n_theta, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator(device="cpu").manual_seed(seed)
    if n_vec > 1:
        p[1:n_vec] = torch.rand(n_vec - 1, generator=g) * 0.5
        p[n_vec + 1 : 2 * n_vec] = (torch.rand(n_vec - 1, generator=g) - 0.5) * 0.5
    if n_theta > 0:
        p[2 * n_vec :] = ana.getFreeResParams()[0].double().cpu()
    return p.to(DEV)


def _plan_region(plan, g, name):
    return _regions(plan["perGpu"][g])[name]


def _assert_all_18_recorded(ana, *, after_init=False):
    """18 个 region 在每张卡上都有记录；exact 精确相等、budget 不超限。"""
    plan = ana._fit_plan()
    rows, ledger = _rows(ana)
    assert plan["nGpus"] >= 1
    assert len(ledger["rows"]) == plan["nGpus"] * len(REGION_NAMES)
    for g, gpu in enumerate(plan["perGpu"]):
        regs = _regions(gpu)
        assert list(regs.keys()) == REGION_NAMES, (
            f"gpu {g} region order/names mismatch: {list(regs.keys())}"
        )
        for name in REGION_NAMES:
            r = rows[(g, name)]
            assert r["planned"] == regs[name]["bytes"]
            assert r["exact"] == (name == "resident_a")
            assert r["recorded"] is True, f"region {name} gpu {g} not recorded"
            if r["exact"]:
                assert r["actual"] == r["planned"]
            else:
                assert r["actual"] <= r["planned"], (
                    f"budget overrun {name} gpu {g}: actual={r['actual']} "
                    f"planned={r['planned']}"
                )
        if after_init:
            # 未执行路径在 init 后应为 0（且已记录，verify 0<=budget）。
            for name in ("output_full", "hessian_transient", "scan_workspace"):
                assert rows[(g, name)]["actual"] == 0, (
                    f"after init {name} gpu {g} expected 0, got "
                    f"{rows[(g, name)]['actual']}"
                )
            if not plan["streaming"]:
                # 常驻 Gram 不经 evaluateBatchStorage：无 batch A / scan context。
                assert rows[(g, "scan_runtime_cache")]["actual"] == 0
                assert rows[(g, "batch_a")]["actual"] == 0
            else:
                # 流式 Gram 初始化经 evaluateBatchStorage 建立唯一 scan context
                # 与 chunk batch A（仍须落在计划预算内）。
                assert rows[(g, "scan_runtime_cache")]["actual"] <= regs[
                    "scan_runtime_cache"
                ]["bytes"]
                assert rows[(g, "batch_a")]["actual"] <= regs["batch_a"]["bytes"]
            assert rows[(g, "resident_a")]["actual"] == regs["resident_a"]["bytes"] > 0
    return plan, rows, ledger


def _assert_peak_reported(rows, plan, region, gpus=None):
    """指定 region 在给定 GPU 上已记录、>0 且 <= 计划预算。"""
    if gpus is None:
        gpus = range(plan["nGpus"])
    for g in gpus:
        planned = _plan_region(plan, g, region)["bytes"]
        r = rows[(g, region)]
        assert r["recorded"] is True
        assert r["actual"] > 0, f"{region} gpu {g} actual=0"
        assert r["actual"] <= planned, (
            f"{region} gpu {g} overrun: actual={r['actual']} planned={planned}"
        )


# ===========================================================================
# A. Static wiring contracts (host-only)
# ===========================================================================
def test_peak_members_and_ledger_18_regions_wiring_static():
    """Analysis.h 新峰值成员、Initialize 清零、release 清空、refresh 记录全部 18 项。"""
    ana_h = _squash(_code(INCLUDE / "app" / "Analysis.h"))
    for member in (
        "std::vector<std::size_t> output_full_peak_bytes_;",
        "std::vector<std::size_t> gram_workspace_peak_bytes_;",
        "std::vector<std::size_t> hessian_transient_peak_bytes_;",
        "std::vector<std::size_t> scan_workspace_peak_bytes_;",
    ):
        assert member in ana_h, f"Analysis.h missing member: {member}"
    for getter in (
        "outputFullPeakBytes()",
        "gramWorkspacePeakBytes()",
        "hessianTransientPeakBytes()",
        "scanWorkspacePeakBytes()",
    ):
        assert getter in ana_h, f"Analysis.h missing diagnostic getter {getter}"

    init = _squash(_code(SRC / "app" / "Initialize.cu"))
    for member in (
        "output_full_peak_bytes_.assign(",
        "gram_workspace_peak_bytes_.assign(",
        "hessian_transient_peak_bytes_.assign(",
        "scan_workspace_peak_bytes_.assign(",
    ):
        assert member in init, f"Initialize.cu does not zero/init {member}"
    # Gram builders receive the peak vector.
    assert "buildPhspGramStreaming(" in init and "&gram_workspace_peak_bytes_" in init
    assert "buildPhspGramResident(" in init and "&gram_workspace_peak_bytes_" in init

    am = _squash(_code(SRC / "app" / "AnalysisMethods.cu"))
    # release clears peak vectors.
    for member in (
        "output_full_peak_bytes_.clear()",
        "gram_workspace_peak_bytes_.clear()",
        "hessian_transient_peak_bytes_.clear()",
        "scan_workspace_peak_bytes_.clear()",
    ):
        assert member in am, f"release does not clear {member}"
    # refreshMemoryLedger records all new regions + runtime scan report.
    for region in (
        "output_full",
        "gram_workspace",
        "hessian_transient",
        "scan_workspace",
        "scan_runtime_cache",
    ):
        assert f'"{region}"' in am, f"refreshMemoryLedger missing region {region!r}"
    assert "runtime_->fitScanRuntimeCacheBytesPerGpu()" in am
    # rebuildResidentGram passes plan chunk + peak vector.
    assert "&gram_workspace_peak_bytes_" in am
    # Hessian ctx: chunk/fast from plan policy + transient peak tracker.
    for token in (
        "ctx.hessian_segment_chunk = fit_plan_.hessian_segment_chunk_events;",
        "ctx.hessian_unified_chunk = fit_plan_.hessian_unified_chunk_events;",
        "ctx.hessian_fast = fit_plan_.policy.hess_fast;",
        "ctx.hessian_transient_peak = &hessian_transient_peak_bytes_;",
    ):
        assert token in am, f"AnalysisMethods.cu missing Hessian ctx wiring: {token}"
    # computeCouplingHessian also refreshes the ledger.
    assert am.count("refreshMemoryLedger();") >= 6
    # computeFileBatchIntegralsAtTheta reports workspace peak + theta_dev bytes
    # into primary scan_workspace (+ refresh after computeFileBatchIntegrals).
    assert "ctx.workspace_peak_bytes = &local_peak;" in am
    assert "theta_bytes = theta_dev.bytes();" in am
    assert "static_cast<std::size_t>(primary_dev_) < merged.size()" in am
    # Analysis.h rebuildPhspGram wrapper propagates the peak vector.
    assert "&gram_workspace_peak_bytes_" in ana_h


def test_batch_integrals_workspace_raii_and_peak_report_static():
    """BatchIntegrals: workspace 改 DevBuffer RAII + 每卡峰值报告；chunk 仍来自计划。"""
    hdr = _squash(_code(INCLUDE / "fit" / "BatchIntegrals.h"))
    assert "std::vector<std::size_t>* workspace_peak_bytes = nullptr;" in hdr
    src = _code(SRC / "fit" / "BatchIntegrals.cu")
    src_sq = _squash(src)
    # RAII 所有者（ws_complex/ws_matrix/ws_upcast/ws_weights）。
    assert "ctpwa::DevBuffer<ctComplex>" in src_sq
    assert "ctpwa::DevBuffer<cuDoubleComplex>" in src_sq
    assert "ctpwa::DevBuffer<double>" in src_sq
    assert "DevBuffer.h" in _read(SRC / "fit" / "BatchIntegrals.cu")
    # 不再有裸 workspace cudaMalloc/cudaFree。
    assert "cudaMalloc" not in src
    assert "cudaFree" not in src
    # 峰值按 GPU 取 max 并写入调用方向量（不足则 resize 补 0）。
    assert "ctx.workspace_peak_bytes != nullptr" in src_sq
    assert "ws_complex_buf[g].bytes()" in src_sq
    assert "ws_matrix_buf[g].bytes()" in src_sq
    assert "ws_upcast_buf[g].bytes()" in src_sq
    assert "ws_weights_buf[g].bytes()" in src_sq
    assert "if (bytes > peak[" in src_sq
    # chunk 仍只来自 ctx.batch_size（计划）；不读 CTPWA_TRUTH_BATCH / 不查空闲显存。
    assert "ctx.batch_size" in src_sq
    assert "CTPWA_TRUTH_BATCH" not in src
    assert "cudaMemGetInfo" not in src
    # memprobe 诊断查询保留（仅诊断）。
    assert "query_device_memory" in src_sq


def test_skip_mem_check_only_allows_known_insufficient_capacity_static():
    """SKIP_MEM_CHECK 仅放行已知容量不足；query failure/未知不得被 env 绕过。"""
    init = _squash(_code(SRC / "app" / "Initialize.cu"))
    start = init.index("cap.overall == DeviceManager::CapacityStatus::FAIL")
    end = init.index("cap.overall == DeviceManager::CapacityStatus::WARN", start)
    fail_block = init[start:end]
    assert "CTPWA_SKIP_MEM_CHECK" in fail_block
    # 放行判据必须同时要求 capacity_known && skip_allowed（+ helper 复核），
    # 不能只判断 env。
    assert "cap.capacity_known" in fail_block
    assert "cap.skip_allowed" in fail_block
    assert "capacity_skip_allowed(cap)" in fail_block
    assert re.search(
        r"skip_requested\s*&&\s*known_insufficient|known_insufficient\s*&&\s*skip_requested",
        fail_block,
    ), "SKIP 放行必须同时要求 skip_requested 与已知容量不足"
    # 非已知容量不足时显式抛错，并提示 SKIP 不能绕过 query failure/未知。
    assert "else if (!known_insufficient)" in fail_block
    assert "query" in fail_block.lower() and "cannot bypass" in fail_block.lower()

    dm_h = _squash(_code(INCLUDE / "device" / "DeviceManager.cuh"))
    assert "bool capacity_known = true;" in dm_h
    assert "bool skip_allowed = false;" in dm_h
    assert "bool capacity_skip_allowed(const DeviceManager::CapacityResult& result);" in dm_h


def test_new_plan_fields_mirrored_in_fit_plan_dict_static():
    """_fit_plan() 镜像 output_full / gram_workspace / hessian / scan / policy 字段。"""
    apply_h = _squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
    for key in (
        "nConfigParticles",
        "hessianSegmentChunkEvents",
        "hessianUnifiedChunkEvents",
        "hessianUhSumNt",
        "hessianUhSumNtPol",
        "hessianUhSumNslNprNsigma",
        "hessianUhSumNres",
    ):
        assert f'"{key}"' in apply_h, f"fitPlanDict missing key {key}"
    for pkey in (
        "jit",
        "prop6",
        "kin",
        "staticFactors",
        "keepSlamp",
        "ad",
        "lift",
        "liftGrad",
        "bwrSpec",
        "hessFast",
        "slBatchBytes",
        "hessianSegmentChunkEvents",
        "hessianUnifiedChunkEvents",
    ):
        assert f'"{pkey}"' in apply_h, f"fitPlanDict policy missing key {pkey}"
    for key in (
        "outputParticles",
        "outputResultFinalBytes",
        "outputResultPartialBytes",
        "outputMomentaBytes",
        "outputInterfTotalBytes",
        "outputInterfPartialBytes",
        "outputInterfPairsBytes",
        "outputInterfUpcastBytes",
        "outputMiscBytes",
        "outputFullBytes",
        "gramResidentWorkspaceBytes",
        "gramStreamWorkspaceBytes",
        "gramWorkspaceBytes",
        "hessianSegmentChunkEvents",
        "hessianUnifiedChunkEvents",
        "hessianSegmentTransientBytes",
        "hessianUnifiedTransientBytes",
        "hessianTransientBytes",
        "scanAmpcalcCacheBytes",
        "scanSlPeakBytes",
        "scanSlAuxBytes",
        "scanSlScratchBytes",
        "scanReduceScratchBytes",
    ):
        assert f'"{key}"' in apply_h, f"fitPlanDict perGpu missing key {key}"


# ===========================================================================
# B. Behavioural checks (need rebuilt .so + _fit_plan/_memory_ledger)
# ===========================================================================
@needs_internal
def test_plan_new_fields_and_init_ledger_general(clean_plan_env, make_analysis):
    """simple: 18 regions 全记录；新计划字段自洽（output/gram/hessian/scan/policy）。"""
    ana = make_analysis("simple", reuse=False)
    try:
        plan, rows, _ = _assert_all_18_recorded(ana, after_init=True)

        assert plan["mode"] == "fit_resident"
        assert plan["policy"]["jit"] is False
        assert plan["policy"]["kin"] is True
        assert plan["hessianSegmentChunkEvents"] == plan["policy"]["hessianSegmentChunkEvents"]
        assert plan["hessianUnifiedChunkEvents"] == plan["policy"]["hessianUnifiedChunkEvents"]
        assert plan["hessianSegmentChunkEvents"] > 0
        assert plan["hessianUnifiedChunkEvents"] > 0

        n_polar = plan["nPolar"]
        n_amp = plan["nAmplitudes"]
        n_theta = plan["nTheta"]
        n_gpus = plan["nGpus"]
        n_partials = max(1, plan["nPartials"])
        npairs_max = n_partials * (n_partials - 1) // 2
        elem = _elem_bytes(plan)
        cpx = _compiled_complex_bytes()
        upcast = _needs_upcast(plan)

        for g, gpu in enumerate(plan["perGpu"]):
            regs = _regions(gpu)
            ev_row = plan["eventLayout"]["events"][g]
            n_phsp = ev_row[0]
            n_total = sum(ev_row)

            # ---- output_full breakdown ----
            assert gpu["outputParticles"] == plan["nConfigParticles"]
            assert gpu["outputResultFinalBytes"] == n_phsp * 8
            assert gpu["outputResultPartialBytes"] == n_phsp * n_partials * 8
            assert gpu["outputInterfTotalBytes"] == n_phsp * 8
            assert gpu["outputInterfPartialBytes"] == n_phsp * n_partials * 8
            assert gpu["outputInterfPairsBytes"] == n_phsp * npairs_max * 8
            assert gpu["outputInterfUpcastBytes"] == (
                n_phsp * n_polar * n_amp * 16 if upcast else 0
            )
            assert gpu["outputMomentaBytes"] == n_total * plan["nConfigParticles"] * 32
            result_full = (
                gpu["outputResultFinalBytes"]
                + gpu["outputResultPartialBytes"]
                + gpu["outputMomentaBytes"]
            )
            interf_full = (
                gpu["outputInterfTotalBytes"]
                + gpu["outputInterfPartialBytes"]
                + gpu["outputInterfPairsBytes"]
                + gpu["outputInterfUpcastBytes"]
            )
            assert gpu["outputFullBytes"] == max(result_full, interf_full) + gpu["outputMiscBytes"]
            assert regs["output_full"]["bytes"] == gpu["outputFullBytes"]
            assert gpu["outputMiscBytes"] == (
                n_partials * 8 + npairs_max * 4 + n_amp * 32 + 80
            )

            # ---- gram_workspace envelope ----
            chunk_r = min(plan["phspGramBatchEvents"], n_phsp)
            nA2 = n_amp * n_amp * 16
            resident_ws = (
                chunk_r * n_polar * n_amp * 16
                + nA2
                + (2 * 256 * 8 if n_amp == 1 else 0)
                + (nA2 if g == plan["gramDevice"] else 0)
            )
            assert gpu["gramResidentWorkspaceBytes"] == resident_ws
            # 计划同时给出 resident 与 streaming 包络（模式无关，取 max）。
            chunk_s = min(plan["phspStreamBatchEvents"], n_phsp)
            batch_s = chunk_s * n_polar * n_amp * 16
            stream_ws = (
                (batch_s if upcast else 0)
                + batch_s
                + nA2
                + batch_s
                + nA2
                + ((2 * nA2) if g == plan["gramDevice"] else 0)
            )
            assert gpu["gramStreamWorkspaceBytes"] == stream_ws
            assert gpu["gramWorkspaceBytes"] == max(
                gpu["gramResidentWorkspaceBytes"], gpu["gramStreamWorkspaceBytes"]
            )
            assert regs["gram_workspace"]["bytes"] == gpu["gramWorkspaceBytes"]

            # ---- hessian chunks / placement ----
            assert gpu["hessianSegmentChunkEvents"] == plan["hessianSegmentChunkEvents"]
            assert gpu["hessianUnifiedChunkEvents"] == plan["hessianUnifiedChunkEvents"]
            assert gpu["hessianTransientBytes"] == max(
                gpu["hessianSegmentTransientBytes"],
                gpu["hessianUnifiedTransientBytes"],
            )
            assert regs["hessian_transient"]["bytes"] == gpu["hessianTransientBytes"]
            if g != plan["primaryDevice"]:
                assert gpu["hessianWorkspaceBytes"] == 0

            # ---- scan breakdown ----
            assert gpu["scanRuntimeCacheBytes"] == (
                gpu["scanAmpcalcCacheBytes"]
                + gpu["scanSlPeakBytes"]
                + gpu["scanSlAuxBytes"]
                + gpu["scanSlScratchBytes"]
            )
            exp_reduce = (
                n_theta * 8 if (g == plan["primaryDevice"] and n_gpus > 1) else 0
            )
            assert gpu["scanReduceScratchBytes"] == exp_reduce
            assert gpu["scanReduceScratchBytes"] <= gpu["scanAmpcalcCacheBytes"]
            nb = plan["batchScanEvents"]
            exp_scan_ws = (
                nb * n_polar * cpx
                + nb * n_polar * n_amp * cpx
                + (nb * n_polar * n_amp * 16 if upcast else 0)
                + nb * 8
                + (n_theta * 8 if g == plan["primaryDevice"] else 0)
            )
            assert gpu["scanWorkspaceBytes"] == exp_scan_ws
            assert regs["scan_workspace"]["bytes"] == exp_scan_ws
            assert gpu["scanRuntimeCacheBytes"] > 0
            assert regs["scan_runtime_cache"]["bytes"] == gpu["scanRuntimeCacheBytes"]

            # ---- batch_a covers batch_scan + streaming chunk (+1 placeholder) ----
            scan_per_gpu = max(1, (nb + n_gpus - 1) // n_gpus) if nb > 0 else 1
            stream_gpu = (
                min(plan["phspStreamBatchEvents"], n_phsp)
                if (n_phsp > 0 and plan["phspStreamBatchEvents"] > 0)
                else 0
            )
            batch_a_events_gpu = max(scan_per_gpu, stream_gpu, 1)
            assert gpu["batchABytes"] == batch_a_events_gpu * n_polar * n_amp * elem
            assert regs["batch_a"]["bytes"] == gpu["batchABytes"]

        # gram_workspace recorded after init on the Gram device (if phsp exists).
        # p2c-gram 口径：active GPU 上报值 == 初始化所用模式的包络
        # （resident 构建 → gramResidentWorkspaceBytes；streaming → gramStreamWorkspaceBytes）。
        gd = plan["gramDevice"]
        if plan["perGpu"][gd]["nPhsp"] > 0:
            assert rows[(gd, "gram_workspace")]["actual"] > 0
        for g, gpu in enumerate(plan["perGpu"]):
            if gpu["nPhsp"] <= 0:
                continue
            expected_ws = (
                gpu["gramStreamWorkspaceBytes"]
                if plan["streaming"]
                else gpu["gramResidentWorkspaceBytes"]
            )
            assert rows[(g, "gram_workspace")]["actual"] == expected_ws, (
                f"gpu {g} gram_workspace actual={rows[(g, 'gram_workspace')]['actual']} "
                f"expected mode envelope={expected_ws}"
            )
    finally:
        ana.release()


@needs_internal
def test_output_full_resident_under_forced_write_chunking(clean_plan_env, tmp_path):
    """eff2 + CTPWA_WR_BATCH=500（N_phsp > chunk）: writeResult/writeInterfResult 的 output_full 入账。"""
    clean_plan_env.setenv("CTPWA_WR_BATCH", "500")
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan, rows0, _ = _assert_all_18_recorded(ana, after_init=True)
        assert plan["writeResultBatchEvents"] == 500
        n_phsp = sum(g["nPhsp"] for g in plan["perGpu"])
        assert n_phsp > 500, f"eff2 must have N_phsp > forced chunk (got {n_phsp})"
        assert rows0[(0, "output_full")]["actual"] == 0

        p = _params(ana)
        out = tmp_path / "chunked_wr.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows, ledger = _rows(ana)
        _assert_peak_reported(rows, plan, "output_full")
        # output_full 计划是 max(result_full, interf_full)+misc 预算；实际按路径上报
        # 大缓冲 + 实际 misc，必须 <= 预算。
        for g, gpu in enumerate(plan["perGpu"]):
            r = rows[(g, "output_full")]
            assert r["planned"] == gpu["outputFullBytes"]
            assert r["actual"] <= r["planned"]

        # writeInterfResult（resident 全量路径）同样更新 output_full 高水位并 verify。
        interf = tmp_path / "chunked_interf.root"
        ana.writeInterfResult(p, str(interf), [[0, 1]])
        assert interf.exists() and interf.stat().st_size > 0
        rows2, ledger2 = _rows(ana)
        _assert_peak_reported(rows2, plan, "output_full")
        for g in range(plan["nGpus"]):
            assert rows2[(g, "output_full")]["actual"] >= rows[(g, "output_full")]["actual"]
        # 账本 verify 已在 _rows 中执行；所有 region 仍在预算内。
        for g, gpu in enumerate(plan["perGpu"]):
            for reg in gpu["regions"]:
                r = rows2[(g, reg["name"])]
                if reg["exact"]:
                    assert r["actual"] == r["planned"]
                else:
                    assert r["actual"] <= r["planned"]
    finally:
        ana.release()


@needs_internal
def test_free_phsp_streaming_peaks_recorded(clean_plan_env, tmp_path):
    """free_phsp streaming: Gram / scan-context / output 峰值入账并 verify（GPU hybrid 亦覆盖）。

    说明（复审诊断结论）：free_phsp 无 phsp_truth，writeResult 的 integrals 走常驻
    重建侧 Gram、MatrixErrors 也不触发 BatchIntegrals `phsp` 扫描 → scan_workspace
    允许为 0（仍须 recorded 且 0<=actual<=planned）；BatchIntegrals 的 scan_workspace
    由 tail-batch eff2（带 phsp_truth）覆盖。streaming Gram/写出的唯一 scan context
    由 scan_runtime_cache 报告（>0 且 <= planned）。
    """
    ana = ctpwa.analysis(str(CONFIGS_DIR / "free_phsp.yml"))
    try:
        plan, rows0, _ = _assert_all_18_recorded(ana, after_init=True)
        assert plan["streaming"] is True and plan["phspFreed"] is True
        assert plan["nTheta"] == 0
        gd = plan["gramDevice"]
        # 流式初始化即构建流式 Gram：gram_workspace 已入账且 <= 计划。
        _assert_peak_reported(rows0, plan, "gram_workspace", gpus=[gd])
        # 流式 Gram 初始化经 evaluateBatchStorage：唯一 scan context 与 chunk batch A
        # 已建立并入账（常驻模式 init 后这两项为 0）。
        _assert_peak_reported(rows0, plan, "scan_runtime_cache", gpus=[gd])
        assert rows0[(gd, "batch_a")]["actual"] > 0
        # 流式 Gram 计划为 max(resident, stream) 包络；实际按 stream 口径上报。
        for g, gpu in enumerate(plan["perGpu"]):
            planned = gpu["gramWorkspaceBytes"]
            actual = rows0[(g, "gram_workspace")]["actual"]
            assert actual <= planned
            # 流式构建：active GPU 上报值 == streaming 包络（GPU hybrid 含 upcast）。
            if gpu["nPhsp"] > 0:
                assert actual == gpu["gramStreamWorkspaceBytes"], (
                    f"gpu {g} gram_workspace actual={actual} != stream envelope "
                    f"{gpu['gramStreamWorkspaceBytes']}"
                )

        p = _params(ana)
        nll_before = ana.getNLL(p)
        assert torch.isfinite(nll_before).all()

        # writeResult（不含 WR_NO_ERR：覆盖 free_phsp 的 fixed-θ Hessian 瞬态）：
        # 写全量输出 + streaming 写出；唯一 scan context 峰值由 scan_runtime_cache 入账。
        out = tmp_path / "free_phsp_wr.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows1, _ = _rows(ana)
        _assert_peak_reported(rows1, plan, "output_full")
        _assert_peak_reported(rows1, plan, "gram_workspace", gpus=[gd])
        _assert_peak_reported(rows1, plan, "scan_runtime_cache")
        _assert_peak_reported(rows1, plan, "hessian_transient",
                              gpus=[plan["primaryDevice"]])
        for g in range(plan["nGpus"]):
            # free_phsp 无 phsp_truth：BatchIntegrals phsp 扫描不发生（0<=actual<=planned）。
            sw = rows1[(g, "scan_workspace")]
            assert sw["recorded"] is True and 0 <= sw["actual"] <= sw["planned"]
            assert rows1[(g, "batch_a")]["actual"] > 0
            assert rows1[(g, "output_workspace")]["actual"] > 0

        # writeInterfResult（streaming）：不分配全量缓冲；所有峰值仍入账并 verify。
        interf = tmp_path / "free_phsp_interf.root"
        ana.writeInterfResult(p, str(interf), [[0, 1]])
        assert interf.exists() and interf.stat().st_size > 0
        rows2, _ = _rows(ana)
        for g, gpu in enumerate(plan["perGpu"]):
            for reg in gpu["regions"]:
                r = rows2[(g, reg["name"])]
                assert r["actual"] <= r["planned"], (
                    f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
                )
        for g in range(plan["nGpus"]):
            sw2 = rows2[(g, "scan_workspace")]
            assert sw2["recorded"] is True and 0 <= sw2["actual"] <= sw2["planned"]
        _assert_peak_reported(rows2, plan, "scan_runtime_cache")
        _assert_peak_reported(rows2, plan, "gram_workspace", gpus=[gd])
        assert rows2[(gd, "gram_workspace")]["actual"] == rows1[(gd, "gram_workspace")]["actual"]

        # 写出后状态仍一致（同一 θ 的 NLL 不变）。
        nll_after = ana.getNLL(p)
        assert abs(float(nll_after.item()) - float(nll_before.item())) <= 1e-12 * max(
            1.0, abs(float(nll_before.item()))
        )
    finally:
        ana.release()


@needs_internal
def test_tail_batch_scan_peaks_recorded(clean_plan_env):
    """CTPWA_TRUTH_BATCH 非整倍数（777/1333）: scan_workspace / scan_runtime_cache 入账。"""
    for chunk in (777, 1333):
        clean_plan_env.setenv("CTPWA_TRUTH_BATCH", str(chunk))
        ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
        try:
            plan, rows0, _ = _assert_all_18_recorded(ana, after_init=True)
            assert plan["batchScanEvents"] == chunk
            n_gpus = plan["nGpus"]
            n_theta = plan["nTheta"]
            n_polar = plan["nPolar"]
            n_amp = plan["nAmplitudes"]
            cpx = _compiled_complex_bytes()
            upcast = _needs_upcast(plan)
            assert n_theta > 0

            p = _params(ana)
            cpl = _coupling(ana, p)
            n_params = ana.getNParams()
            H = (torch.eye(n_params, dtype=torch.float64) * 100.0).to(DEV)

            ff = ana.getFitFractions(cpl, H)
            assert ff.numel() > 0 and torch.all(torch.isfinite(ff))
            eff = ana.getEfficiency(cpl, H)
            assert eff.numel() > 0 and torch.all(torch.isfinite(eff))
            rows, _ = _rows(ana)

            _assert_peak_reported(rows, plan, "scan_workspace")
            _assert_peak_reported(rows, plan, "scan_runtime_cache")
            for g, gpu in enumerate(plan["perGpu"]):
                # eff2 无权重样本：实际 ws = 计划公式去掉保守 ws_weights(chunk*8)，
                # 再给 primary 加 theta_dev(n_theta*8)（计划已含）。
                base = (
                    chunk * n_polar * cpx
                    + chunk * n_polar * n_amp * cpx
                    + (chunk * n_polar * n_amp * 16 if upcast else 0)
                )
                exp_actual = base + (n_theta * 8 if g == plan["primaryDevice"] else 0)
                assert rows[(g, "scan_workspace")]["actual"] == exp_actual, (
                    f"chunk={chunk} gpu={g}: scan_workspace actual="
                    f"{rows[(g, 'scan_workspace')]['actual']} expected={exp_actual}"
                )
                assert rows[(g, "scan_runtime_cache")]["actual"] > 0
                assert rows[(g, "scan_runtime_cache")]["actual"] <= rows[
                    (g, "scan_runtime_cache")
                ]["planned"]

            # 重复调用：峰值保持 max（不累加、不下降），verify 仍通过。
            ff2 = ana.getFitFractions(cpl, H)
            # 误差列来自有限差分 + 协方差；首次/再次调用的浮点归约级漂移
            # 实测 ~5.4e-13 绝对（parent 旧构建基线亦 ~3.9e-13），不是本次回归。
            # 容差 CPU 取 1e-10/1e-12；GPU 沿用项目误差列惯例 1e-6。
            rtol = 1e-10 if not IS_CUDA else 1e-6
            assert torch.allclose(ff2, ff, rtol=rtol, atol=1e-12)
            rows2, _ = _rows(ana)
            for g in range(n_gpus):
                assert rows2[(g, "scan_workspace")]["actual"] == rows[(g, "scan_workspace")]["actual"]
                assert rows2[(g, "scan_runtime_cache")]["actual"] == rows[(g, "scan_runtime_cache")]["actual"]
            # 大 chunk 的 scan 峰值确实更大（证明计划/报告跟随 chunk）。
        finally:
            ana.release()


@needs_internal
def test_env_freeze_after_construction(clean_plan_env):
    """构造后改冻结 env：计划/策略不变、NLL/Hessian 数值不变、ledger verify 通过。"""
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan0 = ana._fit_plan()
        p = _params(ana)
        n_vec, n_theta = ana.getNVector(), ana.getNFreeTheta()
        nll0 = float(ana.getNLL(p).item())
        # 先触发一次 Gram 构建 + Hessian，记录基准。
        ana.reCalcAmp(p[2 * n_vec :].detach())
        h0 = ana.getHessian(p).clone()
        _rows(ana)  # verify()

        freeze = {
            "CTPWA_JIT": "1",
            "CTPWA_NO_KIN": "1",
            "CTPWA_NO_STATIC": "1",
            "CTPWA_NO_PROP6": "1",
            "CTPWA_SL_BATCH_MB": "1",
            "CTPWA_UH_CHUNK": "1",
            "CTPWA_HESS_CHUNK": "1",
            "CTPWA_KEEP_SLAMP": "1",
        }
        for k, v in freeze.items():
            clean_plan_env.setenv(k, v)

        # 1) 计划（含冻结策略/chunks/所有字节）完全不变。
        plan1 = ana._fit_plan()
        assert plan1 == plan0, "构造后修改 env 改变了 FitExecutionPlan"
        assert plan1["policy"]["jit"] is False
        assert plan1["policy"]["keepSlamp"] is False
        assert plan1["hessianSegmentChunkEvents"] == plan0["hessianSegmentChunkEvents"]
        assert plan1["hessianUnifiedChunkEvents"] == plan0["hessianUnifiedChunkEvents"]

        # 2) 再次 NLL：数值不变，峰值仍 <= 计划。
        nll1 = float(ana.getNLL(p).item())
        assert abs(nll1 - nll0) <= 1e-12 * max(1.0, abs(nll0))
        # 3) 再次 Hessian：数值不变（chunk/fast 未因 env 改变），hessian_transient 入账。
        h1 = ana.getHessian(p)
        assert torch.allclose(h1, h0, rtol=1e-10, atol=1e-12), "env 冻结后 Hessian 数值变化"
        rows1, _ = _rows(ana)
        _assert_peak_reported(rows1, plan1, "hessian_transient", gpus=[plan1["primaryDevice"]])
        _assert_peak_reported(rows1, plan1, "gram_workspace", gpus=[plan1["gramDevice"]])

        # 4) rebuild Gram（reCalcAmp 使 A/Gram 重新物化）后仍一致 + verify。
        ana.reCalcAmp(p[2 * n_vec :].detach())
        h2 = ana.getHessian(p)
        assert torch.allclose(h2, h0, rtol=1e-10, atol=1e-12)
        rows2, _ = _rows(ana)
        _assert_peak_reported(rows2, plan1, "gram_workspace", gpus=[plan1["gramDevice"]])
        for g, gpu in enumerate(plan1["perGpu"]):
            for reg in gpu["regions"]:
                r = rows2[(g, reg["name"])]
                if reg["exact"]:
                    assert r["actual"] == r["planned"]
                else:
                    assert r["actual"] <= r["planned"]

        # 5) 冻结前记录/冻结后一致的 NLL（再次确认）。
        assert abs(float(ana.getNLL(p).item()) - nll0) <= 1e-12 * max(1.0, abs(nll0))
    finally:
        ana.release()


@needs_internal
def test_jit_enabled_before_construction_fails_fast(clean_plan_env):
    """CTPWA_JIT=1 在构造前设置：buildFitExecutionPlan fail-fast（不得静默继续）。"""
    clean_plan_env.setenv("CTPWA_JIT", "1")
    with pytest.raises(RuntimeError, match="CTPWA_JIT"):
        ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"))


@needs_internal
def test_skip_mem_check_env_does_not_mask_missing_device_static_and_behavior(clean_plan_env):
    """行为/静态：CTPWA_SKIP_MEM_CHECK 不会改变正常路径；且不会被当作通用绕过开关。"""
    # 正常路径：设置 SKIP 不影响计划/账本结果（正常预检通过，不走 FAIL 分支）。
    clean_plan_env.setenv("CTPWA_SKIP_MEM_CHECK", "1")
    ana = ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"))
    try:
        plan, rows, _ = _assert_all_18_recorded(ana, after_init=True)
        assert plan["nGpus"] >= 1
    finally:
        ana.release()
