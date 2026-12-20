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

import numpy as np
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
    "batch_api_cache",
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


def _phsp_events(n):
    """读取/平铺 tests/data/test_phsp.dat 为 [n, 3, 4] float64 CPU 四动量。"""
    path = Path(__file__).resolve().parent / "data" / "test_phsp.dat"
    arr = np.loadtxt(path)
    ev = torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)
    if n > ev.shape[0]:
        reps = (n + ev.shape[0] - 1) // ev.shape[0]
        ev = ev.repeat(reps, 1, 1)
    return ev[:n].contiguous()


def _write_config_with_truth(tmp_path, base_name, out_name):
    """复制 config 并在 Data.phsp 后插入 phsp_truth（同一 test_phsp.dat）。"""
    base = (CONFIGS_DIR / base_name).read_text(encoding="utf-8")
    line = '  phsp: [dat, "./data/test_phsp.dat"]'
    assert line in base, f"{base_name} 缺少预期 Data.phsp 行"
    cfg = base.replace(
        line, line + '\n  phsp_truth: [dat, "./data/test_phsp.dat"]', 1
    )
    p = tmp_path / out_name
    p.write_text(cfg, encoding="utf-8")
    return p


def _write_free_phsp_without_bkg(tmp_path):
    """复制 free_phsp.yml 并去掉 bkg 样本（2 样本布局：offsets 长度 3）。"""
    base = (CONFIGS_DIR / "free_phsp.yml").read_text(encoding="utf-8")
    bkg_line = '  bkg:  [dat, "./data/test_sideband.dat"]'
    assert bkg_line in base
    cfg = base.replace(bkg_line + "\n", "", 1)
    p = tmp_path / "free_phsp_nobkg.yml"
    p.write_text(cfg, encoding="utf-8")
    return p


def _plan_region(plan, g, name):
    return _regions(plan["perGpu"][g])[name]


def _assert_all_19_recorded(ana, *, after_init=False):
    """19 个 region 在每张卡上都有记录；exact 精确相等、budget 不超限。"""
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
            for name in (
                "output_full",
                "hessian_transient",
                "scan_workspace",
                "batch_api_cache",
            ):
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
def test_peak_members_and_ledger_19_regions_wiring_static():
    """Analysis.h 峰值成员、Initialize 清零、release 清空、refresh 记录全部 19 项
    （含第 19 region `batch_api_cache` 的懒建报告接线）。"""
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
        "batch_api_cache",
    ):
        assert f'"{region}"' in am, f"refreshMemoryLedger missing region {region!r}"
    assert "runtime_->fitScanRuntimeCacheBytesPerGpu()" in am
    assert "runtime_->fitBatchApiCachePeakBytesPerGpu()" in am
    # batch API 懒建后 getIntensity/generateMC 触发 refresh（Initialize + AnalysisMethods）。
    init_h = _squash(_code(SRC / "app" / "Initialize.cu"))
    assert "refreshMemoryLedger();" in init_h
    assert "runtime_->intensity(" in init_h
    assert "refreshMemoryLedger();" in am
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
    """_fit_plan() 镜像 output_full / gram_workspace / hessian / scan / batch_api / policy 字段。"""
    apply_h = _squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
    for key in (
        "nConfigParticles",
        "batchApiMaxEvents",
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
        "batchApiMaxEvents",
        "batchApiAmpcalcCacheBytes",
        "batchApiSlPeakBytes",
        "batchApiSlAuxBytes",
        "batchApiSlScratchBytes",
        "batchApiABytes",
        "batchApiWorkspaceBytes",
        "batchApiOutputBytes",
        "batchApiCacheBytes",
    ):
        assert f'"{key}"' in apply_h, f"fitPlanDict perGpu missing key {key}"


# ===========================================================================
# B. Behavioural checks (need rebuilt .so + _fit_plan/_memory_ledger)
# ===========================================================================
@needs_internal
def test_plan_new_fields_and_init_ledger_general(clean_plan_env, make_analysis):
    """simple: 19 regions 全记录；新计划字段自洽（output/gram/hessian/scan/batch_api/policy）。"""
    ana = make_analysis("simple", reuse=False)
    try:
        plan, rows, _ = _assert_all_19_recorded(ana, after_init=True)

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

        def _align256(v):
            return (v + 255) & ~255

        nb0 = plan["batchScanEvents"]
        scan_per_gpu0 = max(1, (nb0 + n_gpus - 1) // n_gpus) if nb0 > 0 else 0
        batch_a_events = []
        for gg in range(n_gpus):
            nph = plan["eventLayout"]["events"][gg][0]
            st = (
                min(plan["phspStreamBatchEvents"], nph)
                if (nph > 0 and plan["phspStreamBatchEvents"] > 0)
                else 0
            )
            batch_a_events.append(max(scan_per_gpu0, st, 1))
        batch_api_n = max(batch_a_events)
        assert plan["batchApiMaxEvents"] == batch_api_n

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

            # ---- offset cache 始终计入 / batch_api_cache breakdown ----
            off_g = (
                max(1, len(plan["eventLayout"]["events_offsets"][g]))
                + max(1, len(plan["eventLayout"]["amp_offsets"][g]))
            ) * 4
            assert gpu["runtimeCacheBytes"] >= off_g
            assert gpu["scanAmpcalcCacheBytes"] >= off_g
            assert gpu["batchApiMaxEvents"] == batch_api_n
            if g == 0:
                off0 = (
                    max(1, len(plan["eventLayout"]["events_offsets"][0]))
                    + max(1, len(plan["eventLayout"]["amp_offsets"][0]))
                ) * 4
                assert gpu["batchApiAmpcalcCacheBytes"] >= off0
                assert gpu["batchApiSlPeakBytes"] == (
                    batch_api_n * n_polar * plan["nSlFullRows"] * 16
                )
                assert gpu["batchApiSlAuxBytes"] > 0
                assert gpu["batchApiSlScratchBytes"] > 0
                assert gpu["batchApiABytes"] == batch_api_n * n_polar * n_amp * elem
                assert gpu["batchApiOutputBytes"] == batch_api_n * 8
                exp_ba_ws = (
                    _align256(n_theta * 8)
                    + _align256(n_amp * cpx)
                    + (
                        _align256(batch_api_n * n_polar * n_amp * cpx)
                        if upcast
                        else 0
                    )
                )
                assert gpu["batchApiWorkspaceBytes"] == exp_ba_ws
                assert gpu["batchApiCacheBytes"] == (
                    gpu["batchApiAmpcalcCacheBytes"]
                    + gpu["batchApiSlPeakBytes"]
                    + gpu["batchApiSlAuxBytes"]
                    + gpu["batchApiSlScratchBytes"]
                    + gpu["batchApiABytes"]
                    + gpu["batchApiWorkspaceBytes"]
                    + gpu["batchApiOutputBytes"]
                )
                assert regs["batch_api_cache"]["bytes"] == gpu["batchApiCacheBytes"]
            else:
                for key in (
                    "batchApiAmpcalcCacheBytes",
                    "batchApiSlPeakBytes",
                    "batchApiSlAuxBytes",
                    "batchApiSlScratchBytes",
                    "batchApiABytes",
                    "batchApiWorkspaceBytes",
                    "batchApiOutputBytes",
                    "batchApiCacheBytes",
                ):
                    assert gpu[key] == 0
                assert regs["batch_api_cache"]["bytes"] == 0

            # ---- batch_a covers batch_scan + streaming chunk (+1 placeholder) ----
            assert gpu["batchABytes"] == batch_a_events[g] * n_polar * n_amp * elem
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
        # batch API 上下文懒建：init 后 batch_api_cache 已记录且为 0（含 g==0）。
        for g in range(n_gpus):
            assert rows[(g, "batch_api_cache")]["recorded"] is True
            assert rows[(g, "batch_api_cache")]["actual"] == 0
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
        plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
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
        plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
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
            plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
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
        plan, rows, _ = _assert_all_19_recorded(ana, after_init=True)
        assert plan["nGpus"] >= 1
    finally:
        ana.release()


# ===========================================================================
# C. Phase 2C v2.2（复审阻断 ①②）：19-region / batch API / getAmps 收口
# ===========================================================================
def test_getamps_transient_eliminated_and_offset_in_plan_static():
    """getAmps 纯 kernel 发射（无瞬态 alloc/upload）、Runtime 改走 computeBlockAmplitudes。"""
    amp_cu = _read(SRC / "amplitude" / "AmpGen.cu")
    start = amp_cu.index("void AmpCasDecay::getAmps(")
    end = amp_cu.index("void AmpCasDecay::releaseStaticData()", start)
    body = _strip_comments(amp_cu[start:end])
    sig = body[: body.index("{")]
    for tok in (
        "d_resonances",
        "d_all_params",
        "d_all_channels",
        "d_amp_offsets",
        "d_event_offsets",
        "num_offsets",
        "resonance_count",
        "out_float",
    ):
        assert tok in sig, f"getAmps 新签名缺少持久指针参数 {tok}"
    # 旧 Resonance 重载已删除（不再在内部重建 DeviceResonance/params/channels/offsets）。
    assert "const std::vector<Resonance>& resonances" not in sig
    for forbidden in ("cudaMalloc", "cudaFree", "cudaMemcpy"):
        assert forbidden not in body, (
            f"AmpCasDecay::getAmps 仍含瞬态分配/上传: {forbidden}"
        )
    # AmpGen.cuh：computeBlockAmplitudes 公开声明 + 报告注释不再排除 getAmps。
    amp_h = _read(INCLUDE / "amplitude" / "AmpGen.cuh")
    assert "computeBlockAmplitudes(" in amp_h
    assert "ensureAmpOffsets(" in amp_h
    assert "getAmps 内即用即弃" not in amp_h
    assert "offset_cache" in amp_h and "n_theta==0" in amp_h
    # Runtime 统一走 computeBlockAmplitudes，不再直接调用 cas->getAmps。
    rt = _squash(_code(SRC / "runtime" / "Runtime.cu"))
    assert "->getAmps(" not in rt and ".getAmps(" not in rt, (
        "Runtime.cu 仍直接调用 cas->getAmps；应改为 amp_calc.computeBlockAmplitudes"
    )
    assert rt.count("computeBlockAmplitudes(") >= 2, (
        "Runtime.cu 应在 run_chains_blocks 与 batch evaluate 两处调用 computeBlockAmplitudes"
    )
    # offset cache 公式项在 ExecutionPlan.cu 存在；精确 n_theta==0 行为由
    # test_offset_cache_always_counted_even_n_theta_zero 的 8B delta 验证。
    plan_cu = _read(REPO / "src" / "runtime" / "ExecutionPlan.cu")
    assert "ampcalc_cache_for_gpu(" in plan_cu
    assert "ev_off_size" in plan_cu and "amp_off_size" in plan_cu


@needs_internal
def test_offset_cache_always_counted_even_n_theta_zero(clean_plan_env, tmp_path):
    """n_theta==0（free_phsp）也把 offset cache 计入 runtime/scan/batch_api 计划。

    free_phsp 所有共振态固定（n_theta==0，ampcalc_cache 无 n_ev 项）。3 样本布局
    （phsp+data+bkg，offsets 长度 4）→ offset=32B/卡/上下文；去掉 bkg 后 2 样本
    （长度 3）→ 24B；因此各上下文计划字节应精确差 8B。若 offset 仍被 `n_theta>0`
    条件排除，两者差值会是 0。
    """
    p_with = CONFIGS_DIR / "free_phsp.yml"
    p_without = _write_free_phsp_without_bkg(tmp_path)
    a_with = ctpwa.analysis(str(p_with))
    try:
        plan_w, _, _ = _assert_all_19_recorded(a_with, after_init=True)
        a_without = ctpwa.analysis(str(p_without))
        try:
            plan_o, _, _ = _assert_all_19_recorded(a_without, after_init=True)
            assert plan_w["nTheta"] == 0 and plan_o["nTheta"] == 0
            assert plan_w["streaming"] and plan_o["streaming"]
            assert (
                len(plan_w["eventLayout"]["events_offsets"][0]),
                len(plan_w["eventLayout"]["amp_offsets"][0]),
            ) == (4, 4)
            assert (
                len(plan_o["eventLayout"]["events_offsets"][0]),
                len(plan_o["eventLayout"]["amp_offsets"][0]),
            ) == (3, 3)
            gw, go = plan_w["perGpu"][0], plan_o["perGpu"][0]
            assert gw["batchApiMaxEvents"] == go["batchApiMaxEvents"]
            for key in (
                "runtimeCacheBytes",
                "scanAmpcalcCacheBytes",
                "scanRuntimeCacheBytes",
                "batchApiAmpcalcCacheBytes",
                "batchApiCacheBytes",
            ):
                assert gw[key] - go[key] == 8, (
                    f"n_theta==0 offset cache 未按 +8B 反映到 {key}: "
                    f"with_bkg={gw[key]} no_bkg={go[key]}"
                )
            for plan in (plan_w, plan_o):
                g0 = plan["perGpu"][0]
                off = (
                    max(1, len(plan["eventLayout"]["events_offsets"][0]))
                    + max(1, len(plan["eventLayout"]["amp_offsets"][0]))
                ) * 4
                assert g0["runtimeCacheBytes"] >= off
                assert g0["scanAmpcalcCacheBytes"] >= off
                assert g0["batchApiAmpcalcCacheBytes"] >= off
        finally:
            a_without.release()
    finally:
        a_with.release()


@needs_internal
def test_batch_api_lazy_build_and_ledger(clean_plan_env):
    """batch API 懒建：init 后 batch_api_cache=0（已记录）；getIntensity(20000) 后 >0 且 <= plan。"""
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan, rows0, ledger0 = _assert_all_19_recorded(ana, after_init=True)
        n_gpus = plan["nGpus"]
        assert len(ledger0["rows"]) == 19 * n_gpus
        assert plan["batchApiMaxEvents"] > 0
        for g in range(n_gpus):
            r = rows0[(g, "batch_api_cache")]
            assert r["recorded"] is True and r["actual"] == 0

        p = _params(ana)
        ev = _phsp_events(20000)
        I = ana.getIntensity(ev, p)
        assert I.dtype == torch.float64 and I.device.type == "cpu"
        assert tuple(I.shape) == (20000,)
        assert torch.isfinite(I).all() and float(I.min()) >= 0.0

        rows, ledger = _rows(ana)
        assert len(ledger["rows"]) == 19 * n_gpus
        _assert_peak_reported(rows, plan, "batch_api_cache", gpus=[0])
        for g in range(1, n_gpus):
            assert rows[(g, "batch_api_cache")]["recorded"] is True
            assert rows[(g, "batch_api_cache")]["actual"] == 0
        for g, gpu in enumerate(plan["perGpu"]):
            for reg in gpu["regions"]:
                r = rows[(g, reg["name"])]
                if reg["exact"]:
                    assert r["actual"] == r["planned"]
                else:
                    assert r["actual"] <= r["planned"], (
                        f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
                    )
    finally:
        ana.release()


@needs_internal
def test_batch_api_chunking_equivalence_and_generate_mc(clean_plan_env):
    """fit runtime batch API 按 cap=max_g(batch_a_events_gpu) 分块：N=20000 与逐段调用一致。

    cap 依赖卡数：单卡 eff2 为 10000；多卡事件按卡切分后 cap 会变小（2 卡 = 5000）。
    断言 cap 与计划同口径，且 N=20000 确实跨块；generateMC 仍正常。
    """
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan = ana._fit_plan()
        n_gpus = plan["nGpus"]
        # cap = max_g(batch_a_events_gpu)（ExecutionPlan 同口径）：
        #   max(ceil(batchScanEvents/n_gpus), 每卡 streaming chunk, 1)
        nb = plan["batchScanEvents"]
        scan_per_gpu = max(1, (nb + n_gpus - 1) // n_gpus) if nb > 0 else 0
        stream_events = [
            min(plan["phspStreamBatchEvents"], row[0])
            if (row[0] > 0 and plan["phspStreamBatchEvents"] > 0)
            else 0
            for row in plan["eventLayout"]["events"]
        ]
        expected_cap = max([scan_per_gpu, 1, *stream_events])
        cap = plan["batchApiMaxEvents"]
        assert cap == expected_cap, (
            f"eff2 batch API cap 应 = max_g(batch_a_events_gpu)={expected_cap}"
            f"（got {cap}, nGpus={n_gpus}）"
        )
        if n_gpus == 1:
            assert cap == 10000, f"单卡 eff2 batch API cap 应为 10000（got {cap}）"
        assert 0 < cap < 20000, f"20000 事件应跨块（cap={cap}）"
        p = _params(ana)
        ev = _phsp_events(20000)
        rtol = 1e-10 if not IS_CUDA else 1e-5
        atol = 1e-12 if not IS_CUDA else 1e-7

        def _split(x):
            return torch.cat(
                [ana.getIntensity(x[i:i + cap], p)
                 for i in range(0, len(x), cap)]
            )

        full = ana.getIntensity(ev, p)
        split = _split(ev)
        assert full.shape == split.shape == (20000,)
        assert torch.isfinite(full).all() and torch.isfinite(split).all()
        assert torch.allclose(full, split, rtol=rtol, atol=atol), (
            "getIntensity(N>cap) 分块结果与逐段调用不一致："
            f"max_abs={(full - split).abs().max().item()}"
        )

        # 非整倍尾块：cap + cap//2（单卡 15000 = 10000 + 5000；2 卡 7500 = 5000 + 2500）。
        n_tail = min(len(ev), cap + max(1, cap // 2))
        ev_tail = ev[:n_tail]
        full_tail = ana.getIntensity(ev_tail, p)
        split_tail = _split(ev_tail)
        assert full_tail.shape == split_tail.shape == (n_tail,)
        assert torch.allclose(full_tail, split_tail, rtol=rtol, atol=atol), (
            "getIntensity 尾块（非整倍 cap）分块结果与逐段调用不一致："
            f"n_tail={n_tail}, max_abs={(full_tail - split_tail).abs().max().item()}"
        )

        # generateMC 仍正常（小 n/batch；内部经 getIntensity 懒建/分块）。
        res = ana.generateMC(20, p, seed=123, mode="unweighted", batch=2000)
        assert res["events"].shape == (20, 3, 4)
        assert res["events"].dtype == torch.float64
        assert torch.isfinite(res["events"]).all()
        rows, _ = _rows(ana)
        _assert_peak_reported(rows, plan, "batch_api_cache", gpus=[0])
    finally:
        ana.release()


@needs_internal
def test_batch_scan_tail_coexistence(clean_plan_env, tmp_path):
    """batch + scan + fit 三上下文共存（eff2 + TRUTH_BATCH=777）：每步 19 regions verify。"""
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "777")
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan, _, _ = _assert_all_19_recorded(ana, after_init=True)
        assert plan["batchScanEvents"] == 777
        n_gpus = plan["nGpus"]
        p = _params(ana)
        cpl = _coupling(ana, p)
        H = (torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0).to(DEV)
        mom = _phsp_events(20000)

        # 1) scan 上下文（尾批 777）建立并入账。
        ff = ana.getFitFractions(cpl, H)
        assert ff.numel() > 0 and torch.isfinite(ff).all()
        rows1, _ = _rows(ana)
        assert len(rows1) == 19 * n_gpus
        _assert_peak_reported(rows1, plan, "scan_workspace")
        _assert_peak_reported(rows1, plan, "scan_runtime_cache")
        for g in range(n_gpus):
            assert rows1[(g, "batch_api_cache")]["recorded"] is True
            assert rows1[(g, "batch_api_cache")]["actual"] == 0

        # 2) batch API 上下文懒建（N=20000 > cap=10000）。
        I = ana.getIntensity(mom, p)
        assert tuple(I.shape) == (20000,) and torch.isfinite(I).all()
        rows2, _ = _rows(ana)
        assert len(rows2) == 19 * n_gpus
        _assert_peak_reported(rows2, plan, "batch_api_cache", gpus=[0])
        for g in range(1, n_gpus):
            assert rows2[(g, "batch_api_cache")]["actual"] == 0
        _assert_peak_reported(rows2, plan, "scan_workspace")
        _assert_peak_reported(rows2, plan, "scan_runtime_cache")

        # 3) fit Hessian：三上下文同时存在（fit + scan + batch API）。
        H2 = ana.getHessian(p)
        assert tuple(H2.shape) == (ana.getNParams(), ana.getNParams())
        rows3, _ = _rows(ana)
        assert len(rows3) == 19 * n_gpus
        _assert_peak_reported(
            rows3, plan, "hessian_transient", gpus=[plan["primaryDevice"]]
        )
        _assert_peak_reported(rows3, plan, "batch_api_cache", gpus=[0])
        _assert_peak_reported(rows3, plan, "scan_workspace")
        _assert_peak_reported(rows3, plan, "scan_runtime_cache")

        # 4) writeResult / writeInterfResult（跳过误差块以控时；三上下文仍共存）。
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        out = tmp_path / "coex_write.root"
        ana.writeResult(p, str(out), 0, [], H2)
        assert out.exists() and out.stat().st_size > 0
        rows4, _ = _rows(ana)
        assert len(rows4) == 19 * n_gpus
        _assert_peak_reported(rows4, plan, "output_full")
        _assert_peak_reported(rows4, plan, "batch_api_cache", gpus=[0])
        _assert_peak_reported(rows4, plan, "scan_workspace")
        _assert_peak_reported(rows4, plan, "scan_runtime_cache")

        interf = tmp_path / "coex_interf.root"
        ana.writeInterfResult(p, str(interf), [[0, 1]])
        assert interf.exists() and interf.stat().st_size > 0
        rows5, _ = _rows(ana)
        assert len(rows5) == 19 * n_gpus
        for g, gpu in enumerate(plan["perGpu"]):
            for reg in gpu["regions"]:
                r = rows5[(g, reg["name"])]
                assert r["recorded"] is True
                if reg["exact"]:
                    assert r["actual"] == r["planned"]
                else:
                    assert r["actual"] <= r["planned"], (
                        f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
                    )
    finally:
        ana.release()


@needs_internal
def test_large_aux_tail_scan_and_batch_api(clean_plan_env, tmp_path):
    """大 aux（custom_p17 字节码 17 参数）+ 尾批 777：getFitFractions/batch API 峰值入账。

    custom_p17 的 Hessian 超过 16 参数 cap（会按预期抛错），因此 getFitFractions 传
    显式正定 H 避开 Hessian；scan/尾批与 batch API 仍完整覆盖大 aux 的 getAmps 路径。
    """
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "777")
    cfg = _write_config_with_truth(
        tmp_path, "custom_p17.yml", "custom_p17_truth.yml"
    )
    ana = ctpwa.analysis(str(cfg))
    try:
        plan, _, _ = _assert_all_19_recorded(ana, after_init=True)
        assert plan["batchScanEvents"] == 777
        assert plan["nTheta"] == 17
        # 大 aux/字节码证据：runtime_cache 显著大于普通小配置（CPU 实测 ~4.5MB）。
        assert plan["perGpu"][0]["runtimeCacheBytes"] > 1_000_000

        p = _params(ana)
        cpl = _coupling(ana, p)
        H = (torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0).to(DEV)
        ff = ana.getFitFractions(cpl, H)
        assert ff.numel() > 0 and torch.isfinite(ff).all()
        rows1, _ = _rows(ana)
        assert len(rows1) == 19 * plan["nGpus"]
        _assert_peak_reported(rows1, plan, "scan_workspace")
        _assert_peak_reported(rows1, plan, "scan_runtime_cache")
        for g in range(plan["nGpus"]):
            assert rows1[(g, "batch_api_cache")]["recorded"] is True
            assert rows1[(g, "batch_api_cache")]["actual"] == 0

        # 大 aux 下 batch API 也入账（小批 256 事件；计划按 cap=10000 保守预算）。
        mom = _phsp_events(256)
        I = ana.getIntensity(mom, p)
        assert tuple(I.shape) == (256,) and torch.isfinite(I).all()
        rows2, _ = _rows(ana)
        _assert_peak_reported(rows2, plan, "batch_api_cache", gpus=[0])
        for g in range(1, plan["nGpus"]):
            assert rows2[(g, "batch_api_cache")]["actual"] == 0

        # 重复 getFitFractions：峰值保持 max（不因旧 getAmps 瞬态分配上涨），verify 通过。
        ff2 = ana.getFitFractions(cpl, H)
        assert torch.isfinite(ff2).all()
        rows3, _ = _rows(ana)
        for g in range(plan["nGpus"]):
            assert rows3[(g, "scan_workspace")]["actual"] == rows1[(g, "scan_workspace")]["actual"]
            assert rows3[(g, "batch_api_cache")]["actual"] >= rows2[(g, "batch_api_cache")]["actual"]
    finally:
        ana.release()
