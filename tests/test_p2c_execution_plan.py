"""Phase 2C (G2C) acceptance: analysis consumes FitExecutionPlan + MemoryLedger.

Replaces ``tests/test_m2_precheck_plan.py`` (which validated the deleted Phase 2B
``FitAllocationAdapter`` / ``MemoryLayout`` precheck path).

Two layers:

A. Static architecture contracts (host-only, no rebuilt ``.so`` required):
   1. ``analysis::initialize`` builds the plan from the immutable ``EventData``
      layout + ``AmpProgram`` (``buildFitExecutionPlan``), prechecks with
      ``DeviceManager::checkCapacity(plan)``, creates the runtime via
      ``RuntimeBuilder::makeFitRuntime(plan)`` and allocates A/Gram through
      ``ExecutionPlanApply`` -- in that order; no ``FitAllocationAdapter`` /
      ``MemoryLayout`` / ``cudaMemGetInfo`` in the app layer;
   2. chunks are consumed from the plan only: ``ResultBuilder`` takes
      ``write_result_batch_events`` / ``phsp_stream_batch_events`` through
      ``ResultBuilderOps``; ``AnalysisWrite`` streams with
      ``fit_plan_.phsp_stream_batch_events``; ``Analysis::phspGramBatchEvents()``
      returns ``fit_plan_.phsp_gram_batch_events``; ``BatchIntegrals`` takes
      ``ctx.batch_size`` (from ``fit_plan_.batch_scan_events``) and no longer
      reads ``CTPWA_TRUTH_BATCH`` or queries free memory;
   3. ``MemoryLedger`` is reset from the plan, records the plan-managed exact and
      budget regions, and ``verify()`` is called at the end of ``initialize`` and
      after ``getNLL`` / ``getHessian`` / ``reCalcAmp`` / ``writeResult`` /
      ``writeInterfResult``;
   4. B3: ``DeviceManager::checkCapacity(plan)`` fails explicitly when the free
      memory query is unknown/zero and never falls back to ``total_memory``.
  5. Phase 2C 复审加固（v2.1/v2.2）：19 个 region（新增 output_full / gram_workspace /
     hessian_transient / batch_api_cache；scan_workspace / scan_runtime_cache 也入账）
     在 init 后全部记录（未用路径记 0，budget 校验 0 <= planned）；计划新增
     output/gram/hessian/scan/batch_api breakdown 字段与冻结 ExecutionPolicy/chunks；
     offset cache 始终计入（runtime_cache/scan_runtime_cache/batch_api_cache，含
     n_theta==0）；写出、Gram 重建、Hessian 瞬态、批扫描与 batch API 峰值均按计划
     预算对账。专项行为回归见 ``tests/test_p2c_hardening.py``；独立真实分配观测见
     ``tests/test_p2c_allocation_audit.py``。

B. Behavioural checks through the internal diagnostics bound in ``main.cu``
   (``analysis._fit_plan()`` / ``analysis._memory_ledger()``; lead-owned
   binding, unstable internal API):
   * simple / with_trans / constraints_fix / free_phsp plans: fields, regions,
     placement, chunk formulas, exact ``resident_a`` reconciliation, budget
     ``actual <= planned``;
   * synthetic ``fix_var`` config: keeping decisions come from the
     ``ParameterPlan`` (SL peak and free theta drop when a chain×JP group has no
     free parameters left);
   * ``free_phsp`` streaming: ``streaming`` flag, double Gram, streaming chunks,
     writeResult/writeInterfResult chunk A and output workspace;
   * ``CTPWA_WR_BATCH`` / ``CTPWA_TRUTH_BATCH`` overrides reflected in the plan
     and in the actual write chunk;
   * ledger refresh after ``getNLL`` / ``getHessian`` / ``writeResult`` /
     ``writeInterfResult`` and ``release()`` cleanup.

Run (CPU build): ``PYTHONPATH=.. CTPWA_QUIET=1 pytest tests/test_p2c_execution_plan.py``
Static-only (before rebuilding ``.so``): ``pytest tests/test_p2c_execution_plan.py -k "not internal"``
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import ctpwa
from conftest import make_params

REPO = Path(__file__).resolve().parent.parent
INCLUDE = REPO / "include"
SRC = REPO / "src"
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"

HAS_INTERNAL_PLAN = hasattr(ctpwa.analysis, "_fit_plan") and hasattr(
    ctpwa.analysis, "_memory_ledger"
)
needs_internal = pytest.mark.skipif(
    not HAS_INTERNAL_PLAN,
    reason="需要 main.cu 的 _fit_plan()/_memory_ledger() 内部诊断绑定（lead 加）",
)

# Plan-relevant env knobs; cleared so behaviour tests are deterministic.
_PLAN_ENV_VARS = (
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


@pytest.fixture
def clean_plan_env(monkeypatch):
    for var in _PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# Source scanning helpers
# ---------------------------------------------------------------------------
def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    """Remove C/C++ comments while preserving string literals and newlines."""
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
        else:  # chr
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


def _app_files():
    return [
        p
        for p in list((INCLUDE / "app").rglob("*")) + list((SRC / "app").rglob("*"))
        if p.is_file()
        and p.suffix in (".h", ".cuh", ".cu", ".cpp")
        and p.name != "main.cu"
    ]


# ===========================================================================
# A. Static architecture contracts (host-only)
# ===========================================================================
def test_initialize_orders_events_plan_precheck_runtime_alloc():
    """EventData → RuntimeEventLayout → plan → precheck → runtime → A/Gram 分配。"""
    raw = _read(SRC / "app" / "Initialize.cu")
    code = _squash(_strip_comments(raw))

    # Event split via the plan-layer helper (not the deleted adapter).
    assert "splitEventsAcrossGpus(" in code
    assert "FitAllocationAdapter" not in code
    assert "MemoryLayout" not in code

    # Plan consumer allocations exist.
    for needle in (
        "ctpwa::EventDataBuilder ed_builder(config_parser_)",
        "ed_builder.build()",
        "ctpwa::RuntimeEventLayout layout",
        "ctpwa::buildFitExecutionPlan(fit_spec, prog, layout)",
        "device_mgr_.checkCapacity(fit_plan_)",
        "builder.makeFitRuntime(fit_plan_)",
        "ctpwa::ExecutionPlanApply::allocateResidentAmplitudes(",
        "ctpwa::ExecutionPlanApply::allocateGram(",
        "memory_ledger_.reset(fit_plan_)",
        "memory_ledger_.verify()",
        "refreshMemoryLedger()",
        "fit_plan_.phsp_stream_batch_events",
        "phspGramBatchEvents()",
        "runtime_->hasFitPlan()",
        # 复审加固：峰值记账向量初始化 + 计划 chunk/预算接线。
        "gram_workspace_peak_bytes_",
        "capacity_skip_allowed(cap)",
    ):
        assert needle in code, f"Initialize.cu missing Phase 2C step/symbol: {needle!r}"

    # Required ordering (single occurrence anchors where unambiguous).
    def pos(needle: str, *, last: bool = False) -> int:
        assert needle in code, f"anchor missing: {needle!r}"
        return code.rindex(needle) if last else code.index(needle)

    p_ev = pos("ed_builder.build()")
    p_layout = pos("ctpwa::RuntimeEventLayout layout")
    p_plan = pos("ctpwa::buildFitExecutionPlan(fit_spec, prog, layout)")
    p_precheck = pos("device_mgr_.checkCapacity(fit_plan_)")
    p_runtime = pos("builder.makeFitRuntime(fit_plan_)")
    p_alloc_a = pos("ctpwa::ExecutionPlanApply::allocateResidentAmplitudes(")
    p_alloc_gram = pos("ctpwa::ExecutionPlanApply::allocateGram(")
    p_adopt = pos("state_.adoptCaches(")
    p_verify = pos("memory_ledger_.verify()", last=True)

    assert p_ev < p_layout < p_plan, "EventData/RuntimeEventLayout 必须先于 buildFitExecutionPlan"
    assert p_plan < p_precheck < p_runtime, (
        "预检必须消费 plan 且先于 makeFitRuntime(plan)（B3）"
    )
    assert p_runtime < p_alloc_a < p_alloc_gram < p_adopt, (
        "分配必须用 plan 且先于 AnalysisState::adoptCaches"
    )
    assert p_adopt < p_verify, "最终 ledger.verify() 必须在 adoptCaches 之后"

    # The precheck failure message reports the plan per-GPU total (not MemoryLayout).
    assert "fit_plan_.per_gpu" in code and "total_bytes()" in code
    assert "CTPWA_SKIP_MEM_CHECK" in raw

    # No free-memory query in the app initialization path.
    assert "cudaMemGetInfo" not in code
    assert "query_device_memory" not in code


def test_no_second_chunk_or_free_memory_formula_in_app_and_fit():
    """分块/布局不再另起公式：无 adapter/MemoryLayout/空闲显存/本地 PHSP_BATCH。"""
    files = _app_files()
    assert files
    for p in files:
        code = _code(p)
        for token in (
            "FitAllocationAdapter",
            "MemoryLayout",
            "cudaMemGetInfo",
            "query_device_memory",
            "writeResultWindowEvents",
            "phspStreamingBatchEvents",
            "planCasKeep",
            "buildMemoryLayout",
            "gpuEventSplit",
            "amplitudeElementBytes",
        ):
            assert not re.search(rf"\b{token}\b", code), (
                f"{p.relative_to(REPO)} still references legacy/second-layout token {token!r}"
            )
    # PhspGramBuild does not query free memory either (chunk comes from args/callback).
    pg_code = _code(SRC / "fit" / "PhspGramBuild.cu")
    assert "cudaMemGetInfo" not in pg_code
    assert "query_device_memory" not in pg_code
    # 复审加固：Gram 构建/重建与写出路径不再查询空闲显存（chunk 全部来自计划）。
    for rel in ("src/fit/PhspGram.cu", "src/output/OutputWorkspace.cu"):
        c = _code(REPO / rel)
        assert "cudaMemGetInfo" not in c, f"{rel} still calls raw cudaMemGetInfo"
        assert "query_device_memory" not in c, f"{rel} should not query free memory"


def test_result_builder_and_write_chunks_come_from_plan():
    """ResultBuilder / AnalysisWrite / Analysis.h 的 chunk 全部来自 FitExecutionPlan。"""
    rb_code = _squash(_code(SRC / "app" / "ResultBuilder.cu"))
    assert "ops.write_result_batch_events" in rb_code
    assert "ops.phsp_stream_batch_events" in rb_code
    assert "writeResultWindowEvents" not in rb_code
    assert "PHSP_BATCH" not in rb_code
    assert "cudaMemGetInfo" not in rb_code

    rb_h = _squash(_code(INCLUDE / "app" / "ResultBuilder.h"))
    assert "int write_result_batch_events = 0;" in rb_h
    assert "int phsp_stream_batch_events = 0;" in rb_h
    assert "std::vector<ctpwa::WriteMemoryPlan> write_memory_plan;" in rb_h
    assert "std::vector<std::size_t>* output_full_peak_bytes = nullptr;" in rb_h

    aw_code = _squash(_code(SRC / "app" / "AnalysisWrite.cu"))
    assert "fit_plan_.phsp_stream_batch_events" in aw_code
    assert "rb_ops.write_result_batch_events = fit_plan_.write_result_batch_events;" in aw_code
    assert "rb_ops.phsp_stream_batch_events = fit_plan_.phsp_stream_batch_events;" in aw_code
    assert "rb_ops.write_memory_plan" in aw_code
    assert "rb_ops.output_full_peak_bytes = &output_full_peak_bytes_;" in aw_code
    assert "writeResultWindowEvents" not in aw_code
    assert "phspStreamingBatchEvents" not in aw_code
    assert "cudaMemGetInfo" not in aw_code
    # both write paths refresh the ledger
    assert aw_code.count("refreshMemoryLedger();") >= 2

    ana_h = _squash(_code(INCLUDE / "app" / "Analysis.h"))
    assert "return fit_plan_.phsp_gram_batch_events > 0" in ana_h
    assert "? fit_plan_.phsp_gram_batch_events" in ana_h
    assert "150000" in ana_h, "plan 未建时应保留 150000 fallback（不查空闲显存）"
    assert "cudaMemGetInfo" not in ana_h
    assert "ctpwa::FitExecutionPlan fit_plan_;" in ana_h
    assert "ctpwa::MemoryLedger memory_ledger_;" in ana_h
    assert "const ctpwa::FitExecutionPlan& fitPlan() const" in ana_h
    assert "const ctpwa::MemoryLedger& memoryLedger() const" in ana_h

    # AnalysisMethods: batch scan chunk + batch A allocation + ledger refresh.
    am_code = _squash(_code(SRC / "app" / "AnalysisMethods.cu"))
    assert "ctx.batch_size = fit_plan_.batch_scan_events;" in am_code
    assert "ctpwa::ExecutionPlanApply::allocateBatchAmplitudes(" in am_code
    assert "fit_plan_, amp_offsets, layout.float_amps" in am_code
    assert "CTPWA_TRUTH_BATCH" not in am_code
    assert "cudaMemGetInfo" not in am_code
    assert am_code.count("refreshMemoryLedger();") >= 7
    # 复审加固：Hessian ctx 从计划/冻结策略填分块与瞬态峰值；批扫描峰值上报。
    assert "ctx.hessian_segment_chunk = fit_plan_.hessian_segment_chunk_events;" in am_code
    assert "ctx.hessian_unified_chunk = fit_plan_.hessian_unified_chunk_events;" in am_code
    assert "ctx.hessian_fast = fit_plan_.policy.hess_fast;" in am_code
    assert "ctx.hessian_transient_peak = &hessian_transient_peak_bytes_;" in am_code
    assert "ctx.workspace_peak_bytes = &local_peak;" in am_code


def test_batch_integrals_takes_chunk_from_ctx_no_env_no_free_query():
    hdr = _squash(_code(INCLUDE / "fit" / "BatchIntegrals.h"))
    assert "int batch_size = 0;" in hdr
    src = _squash(_code(SRC / "fit" / "BatchIntegrals.cu"))
    assert "ctx.batch_size" in src
    assert "CTPWA_TRUTH_BATCH" not in src
    assert "cudaMemGetInfo" not in src
    # The only device-memory query allowed is the backend diagnostic probe.
    assert "query_device_memory" in src


def test_backend_query_and_peer_primitives_used_by_migrated_modules():
    """P2C.3：查询/peer 原语统一走 Backend；迁移模块无裸 cudaMemGetInfo/cudaMemcpyPeer。"""
    migrated = (
        "src/amplitude/AmpGen.cu",
        "src/fit/FullHessian.cu",
        "src/fit/ComputeHessian.cu",
        "src/fit/ComputeResults.cu",
        "src/fit/BatchIntegrals.cu",
        "include/device/BackendHelpers.h",
    )
    for rel in migrated:
        code = _code(REPO / rel)
        assert "cudaMemGetInfo" not in code, f"{rel} still calls raw cudaMemGetInfo"
        assert "query_device_memory" in code, f"{rel} should use backend query primitive"
    mg = _code(INCLUDE / "device" / "MultiGpuStorage.h")
    assert "cudaMemcpyPeer" not in mg, "MultiGpuStorage still calls raw cudaMemcpyPeer"
    assert "peer_copy" in mg, "MultiGpuStorage should use backend peer_copy"
    # Backend 自身保留实现；DeviceManager 用统一查询原语。
    backend = _code(SRC / "device" / "Backend.cpp")
    assert "cudaMemGetInfo" in backend and "cudaMemcpyPeer" in backend
    assert "peer_reduce_sum" in _code(INCLUDE / "device" / "Backend.h")


def test_ledger_recording_and_verify_wired():
    """MemoryLedger 记录计划管理的 exact + budget region，并在关键路径 verify。"""
    # Exact region: resident_a allocated from plan bytes.
    init_code = _squash(_code(SRC / "app" / "Initialize.cu"))
    assert 'ledgerRecordPerGpu( memory_ledger_, "resident_a"' in init_code
    assert 'ctpwa::ExecutionPlanApply::residentAmpBytes(amps_cache, fit_plan_)' in init_code
    assert 'ledgerRecordIfPresent(memory_ledger_, "gram"' in init_code
    assert 'ledgerRecordIfPresent(memory_ledger_, "gram_double"' in init_code
    assert "memory_ledger_.verify();" in init_code
    # 复审加固：各路径峰值向量按 n_gpus 初始化；Gram 构建传计划 chunk + 峰值向量。
    for member in (
        "output_full_peak_bytes_.assign(",
        "gram_workspace_peak_bytes_.assign(",
        "hessian_transient_peak_bytes_.assign(",
        "scan_workspace_peak_bytes_.assign(",
    ):
        assert member in init_code, f"Initialize.cu 未初始化峰值向量 {member}"
    assert "&gram_workspace_peak_bytes_" in init_code

    # Refresh covers all 18 plan regions (fixed order in REGION_NAMES).
    am_code = _squash(_code(SRC / "app" / "AnalysisMethods.cu"))
    for region in REGION_NAMES:
        assert f'"{region}"' in am_code, f"refreshMemoryLedger 未记录 region {region!r}"
    assert "memory_ledger_.verify();" in am_code
    # 复审加固：write/Gram/Hessian/scan 峰值统一入账（不再有未记录瞬态 budget）。
    assert "runtime_->fitScanRuntimeCacheBytesPerGpu()" in am_code
    assert "runtime_->fitBatchApiCachePeakBytesPerGpu()" in am_code
    assert "output_full_peak_bytes_" in am_code
    assert "gram_workspace_peak_bytes_" in am_code
    assert "hessian_transient_peak_bytes_" in am_code
    assert "scan_workspace_peak_bytes_" in am_code
    # Runtime actuals come from the fit runtime's report methods.
    for method in (
        "fitSlTablePeakBytesPerGpu",
        "fitCasAuxPeakBytesPerGpu",
        "fitSlScratchPeakBytesPerGpu",
        "fitAmpCalcCacheBytesPerGpu",
        "fitScanRuntimeCacheBytesPerGpu",
        "fitBatchApiCachePeakBytesPerGpu",
    ):
        assert f"runtime_->{method}()" in am_code, f"ledger 未读取 {method}"
    assert "nll_ws_->totalBytesPerGpu()" in am_code
    assert "hess_ws_ ? hess_ws_->totalBytes()" in am_code
    assert "->bytes()" in am_code and "out_ws_" in am_code
    # Hessian ctx chunk/fast/transient 接线 + computeFileBatchIntegralsAtTheta 峰值。
    assert "ctx.hessian_segment_chunk = fit_plan_.hessian_segment_chunk_events;" in am_code
    assert "ctx.hessian_unified_chunk = fit_plan_.hessian_unified_chunk_events;" in am_code
    assert "ctx.hessian_fast = fit_plan_.policy.hess_fast;" in am_code
    assert "ctx.hessian_transient_peak = &hessian_transient_peak_bytes_;" in am_code
    assert "ctx.workspace_peak_bytes = &local_peak;" in am_code
    # 复审 v2.2：getIntensity / generateMC 后刷新账本（batch_api_cache 懒建入账）。
    init_code_raw = _squash(_code(SRC / "app" / "Initialize.cu"))
    assert "refreshMemoryLedger();" in init_code_raw
    assert "batch_api_cache" in am_code

    # Plan consumer uses plan fields only (no old layout formulas).
    apply_code = _squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
    for needle in (
        "resident_a_bytes",
        "gram_bytes",
        "gram_double_bytes",
        "gram_workspace_bytes",
        "gram_resident_workspace_bytes",
        "gram_stream_workspace_bytes",
        "output_full_bytes",
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_interf_total_bytes",
        "output_interf_partial_bytes",
        "output_interf_pairs_bytes",
        "output_interf_upcast_bytes",
        "output_misc_bytes",
        "hessian_transient_bytes",
        "hessian_segment_chunk_events",
        "hessian_unified_chunk_events",
        "scan_ampcalc_cache_bytes",
        "scan_sl_peak_bytes",
        "scan_sl_aux_bytes",
        "scan_sl_scratch_bytes",
        "scan_reduce_scratch_bytes",
        "batch_api_max_events",
        "batch_api_ampcalc_cache_bytes",
        "batch_api_sl_peak_bytes",
        "batch_api_sl_aux_bytes",
        "batch_api_sl_scratch_bytes",
        "batch_api_a_bytes",
        "batch_api_workspace_bytes",
        "batch_api_output_bytes",
        "batch_api_cache_bytes",
        "batch_a_bytes",
        "plan.gram_device",
        "plan.phsp_freed",
        "ExecutionPlanApply::allocateResidentAmplitudes",
        "ExecutionPlanApply::allocateGram",
        "ExecutionPlanApply::allocateBatchAmplitudes",
    ):
        assert needle in apply_code, f"ExecutionPlanApply.h missing plan consumer token {needle!r}"
    assert "cudaMemGetInfo" not in apply_code


def test_b3_device_manager_plan_precheck_no_total_memory_fallback():
    """B3：plan 预检在查询失败/未知时显式 FAIL，绝不回退 total_memory。"""
    hdr = _squash(_code(INCLUDE / "device" / "DeviceManager.cuh"))
    assert re.search(r"bool\s+free_memory_known\s*=\s*true;", hdr)
    # 复审加固：SKIP 仅放行已知容量不足（capacity_known/skip_allowed + helper）。
    assert "bool capacity_known = true;" in hdr
    assert "bool skip_allowed = false;" in hdr
    assert "bool capacity_skip_allowed(const DeviceManager::CapacityResult& result);" in hdr
    assert re.search(
        r"CapacityResult\s+checkCapacity\(\s*const\s+ctpwa::FitExecutionPlan&\s+plan", hdr
    )
    assert "evaluate_plan_capacity(" in hdr

    src = _squash(_code(SRC / "device" / "DeviceManager.cu"))
    assert re.search(
        r"DeviceManager::checkCapacity\(\s*const\s+ctpwa::FitExecutionPlan&\s+plan", src
    )
    assert re.search(r"DeviceManager::CapacityResult\s+evaluate_plan_capacity\(", src)
    assert "(free memory query failed)" in src
    assert "free_memory_known" in src
    assert "capacity_known" in src and "skip_allowed" in src
    assert "capacity_skip_allowed" in src
    assert "plan.validate();" in src
    # No "unknown free → use total" fallback patterns remain.
    for pat in (
        r"free_memory\s*>\s*0\s*\?\s*free_memory\s*:\s*[^;]*total_memory",
        r"free_memory\s*\?\s*free_memory\s*:\s*[^;]*total_memory",
        r"free_mem\s*>\s*0\s*\?\s*free_mem\s*:\s*[^;]*total_mem",
    ):
        assert not re.search(pat, src), f"DeviceManager still falls back to total memory: {pat}"


def test_phase_2c_deleted_adapter_and_memory_layout():
    """G2C：FitAllocationAdapter / MemoryLayout 已彻底删除（文件、include、代码 token）。"""
    assert not (INCLUDE / "app" / "FitAllocationAdapter.h").exists()
    assert not (INCLUDE / "device" / "MemoryLayout.h").exists()
    for p in list(INCLUDE.rglob("*")) + list(SRC.rglob("*")):
        if p.is_file():
            assert "FitAllocationAdapter" not in p.name
            assert "MemoryLayout" not in p.name
    for p in _app_files():
        code = _code(p)
        assert "FitAllocationAdapter" not in code
        assert "MemoryLayout" not in code
        assert "FitAllocationAdapter.h" not in _read(p)
        assert "MemoryLayout.h" not in _read(p)


# ===========================================================================
# B. Behavioural checks (need rebuilt .so + _fit_plan/_memory_ledger bindings)
# ===========================================================================
def _is_float_so() -> bool:
    return int(ctpwa.build_info()["complex_bytes"]) == 8


def _elem_bytes(plan) -> int:
    return 8 if plan["floatAmps"] else 16


def _needs_upcast(plan) -> bool:
    return bool(plan["floatAmps"]) and not _is_float_so()


def _expected_chunks(plan, n_partials):
    """Independent re-derivation of the plan's chunk formulas (no free memory)."""
    n_polar = plan["nPolar"]
    n_amp = plan["nAmplitudes"]
    per_ev = n_polar * n_amp * 8 + n_partials * 8 + 8
    wr = 100000
    n = (200 * 1024 * 1024) // per_ev
    if n < 2000:
        n = 2000
    if n < wr:
        wr = n
    per_stream = n_polar * n_amp * 8
    stream = 100000
    if per_stream > 0:
        cap = (200 * 1024 * 1024) // per_stream
        if cap < 2000:
            cap = 2000
        if cap < stream:
            stream = cap
    per_gram = n_polar * n_amp * 16
    gram = 150000
    if per_gram > 0:
        gram = (512 * 1024 * 1024) // per_gram
    gram = min(150000, max(1, gram))
    return wr, stream, gram


def _row_map(ledger):
    out = {}
    for r in ledger["rows"]:
        key = (r["device"], r["region"])
        assert key not in out, f"duplicate ledger row {key}"
        out[key] = r
    return out


def _assert_plan_and_ledger(ana, plan, ledger, expect_streaming=None):
    """Plan/ledger structural + reconciliation invariants (backend agnostic)."""
    n_gpus = ana.getNDevices()
    assert plan["mode"] == "fit_resident"
    assert plan["nGpus"] == n_gpus
    assert plan["nPolar"] == ana.getNPolarizations()
    assert plan["nTheta"] == ana.getNFreeTheta()
    assert plan["primaryDevice"] == 0
    assert plan["gramDevice"] == plan["primaryDevice"]
    assert plan["resolved"]["nGpus"] == n_gpus
    assert plan["resolved"]["backend"] in ("cpu", "cuda")
    if expect_streaming is not None:
        assert plan["streaming"] is expect_streaming
        assert plan["phspFreed"] is expect_streaming

    ev = plan["eventLayout"]
    assert ev["nGpus"] == n_gpus
    assert len(ev["events"]) == n_gpus
    assert len(ev["events_offsets"]) == n_gpus
    assert len(ev["amp_offsets"]) == n_gpus
    for g in range(n_gpus):
        assert len(ev["events_offsets"][g]) == len(ev["events"][g]) + 1
        assert len(ev["amp_offsets"][g]) == len(ev["events"][g]) + 1
        assert ev["events_offsets"][g][0] == 0 and ev["amp_offsets"][g][0] == 0

    assert len(plan["perGpu"]) == n_gpus
    elem = _elem_bytes(plan)
    cpx = int(ctpwa.build_info().get("complex_bytes", 16))
    n_polar = plan["nPolar"]
    n_amp = plan["nAmplitudes"]
    n_theta = plan["nTheta"]
    n_part = max(1, plan.get("nPartials", int(ana.getSLVectors().numel())))
    npairs_max = n_part * (n_part - 1) // 2
    upcast = _needs_upcast(plan)
    nA2 = n_amp * n_amp * 16

    # 冻结的策略 / chunk 镜像。
    assert plan["policy"]["hessianSegmentChunkEvents"] == plan["hessianSegmentChunkEvents"]
    assert plan["policy"]["hessianUnifiedChunkEvents"] == plan["hessianUnifiedChunkEvents"]
    assert plan["policy"]["jit"] is False
    assert plan["hessianSegmentChunkEvents"] > 0
    assert plan["hessianUnifiedChunkEvents"] > 0
    assert plan["nConfigParticles"] >= 4

    def _align256(v):
        return (v + 255) & ~255

    # batch API 事件 cap = max_g(batch_a_events_gpu)；batch_api_cache 仅 device 0 非零。
    nb = plan["batchScanEvents"]
    scan_per_gpu = (
        max(1, (nb + n_gpus - 1) // n_gpus) if nb > 0 else 0
    )
    batch_a_events = []
    for g in range(n_gpus):
        nph_g = ev["events"][g][0]
        stream_g = (
            min(plan["phspStreamBatchEvents"], nph_g)
            if (nph_g > 0 and plan["phspStreamBatchEvents"] > 0)
            else 0
        )
        batch_a_events.append(max(scan_per_gpu, stream_g, 1))
    batch_api_n = max(batch_a_events)
    assert plan["batchApiMaxEvents"] == batch_api_n

    total = 0
    for g, gpu in enumerate(plan["perGpu"]):
        assert gpu["device"] == g
        regs = {r["name"]: r for r in gpu["regions"]}
        assert list(regs.keys()) == REGION_NAMES, f"gpu {g} region order/names changed"
        assert sum(r["bytes"] for r in gpu["regions"]) == gpu["totalBytes"]
        total += gpu["totalBytes"]
        # exact resident A = amp_offsets.back() * amp_elem_bytes
        back = ev["amp_offsets"][g][-1] if ev["amp_offsets"][g] else 0
        assert gpu["residentABytes"] == back * elem
        assert regs["resident_a"]["bytes"] == gpu["residentABytes"]
        assert regs["resident_a"]["exact"] is True
        for name in REGION_NAMES:
            if name != "resident_a":
                assert regs[name]["exact"] is False, f"only resident_a is exact (got {name})"
        # gram placement
        gram_expected = plan["nAmplitudes"] ** 2 * 16
        if g == plan["gramDevice"]:
            assert gpu["gramBytes"] == gram_expected
            assert gpu["gramDoubleBytes"] == (
                gram_expected if plan["streaming"] else 0
            )
        else:
            assert gpu["gramBytes"] == 0 and gpu["gramDoubleBytes"] == 0
        # theta / hessian placement (primary only)
        if g == plan["primaryDevice"]:
            assert gpu["thetaBytes"] == plan["nTheta"] * 8
        else:
            assert gpu["thetaBytes"] == 0
            assert gpu["hessianWorkspaceBytes"] == 0
        # weights = all-sample upper bound
        assert gpu["inputWeightsBytes"] == sum(ev["events"][g]) * 8
        # per-GPU counts match layout
        row = ev["events"][g]
        assert gpu["nPhsp"] == row[0]
        assert gpu["nData"] == (row[1] if len(row) > 1 else 0)
        assert gpu["nBkg"] == (row[2] if len(row) > 2 else 0)
        expected_resident = sum(row[1:]) if plan["streaming"] else sum(row)
        assert gpu["nResident"] == expected_resident
        # ---- output_full breakdown ----
        n_phsp = gpu["nPhsp"]
        n_total_g = sum(row)
        assert gpu["outputParticles"] == plan["nConfigParticles"]
        assert gpu["outputResultFinalBytes"] == n_phsp * 8
        assert gpu["outputResultPartialBytes"] == n_phsp * n_part * 8
        assert gpu["outputInterfTotalBytes"] == n_phsp * 8
        assert gpu["outputInterfPartialBytes"] == n_phsp * n_part * 8
        assert gpu["outputInterfPairsBytes"] == n_phsp * npairs_max * 8
        assert gpu["outputInterfUpcastBytes"] == (
            n_phsp * n_polar * n_amp * 16 if upcast else 0
        )
        assert gpu["outputMomentaBytes"] == n_total_g * plan["nConfigParticles"] * 32
        assert gpu["outputMiscBytes"] == n_part * 8 + npairs_max * 4 + n_amp * 32 + 80
        result_branch = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
        )
        interf_branch = (
            gpu["outputInterfTotalBytes"]
            + gpu["outputInterfPartialBytes"]
            + gpu["outputInterfPairsBytes"]
            + gpu["outputInterfUpcastBytes"]
        )
        assert gpu["outputFullBytes"] == (
            max(result_branch, interf_branch) + gpu["outputMiscBytes"]
        )
        assert regs["output_full"]["bytes"] == gpu["outputFullBytes"]
        # ---- gram_workspace envelope (resident & streaming) ----
        chunk_r = min(plan["phspGramBatchEvents"], n_phsp)
        resident_ws = (
            chunk_r * n_polar * n_amp * 16
            + nA2
            + (2 * 256 * 8 if n_amp == 1 else 0)
            + (nA2 if g == plan["gramDevice"] else 0)
        )
        assert gpu["gramResidentWorkspaceBytes"] == resident_ws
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
        assert gpu["gramWorkspaceBytes"] == max(resident_ws, stream_ws)
        assert regs["gram_workspace"]["bytes"] == gpu["gramWorkspaceBytes"]
        # ---- hessian chunks / transient envelope ----
        assert gpu["hessianSegmentChunkEvents"] == plan["hessianSegmentChunkEvents"]
        assert gpu["hessianUnifiedChunkEvents"] == plan["hessianUnifiedChunkEvents"]
        assert gpu["hessianTransientBytes"] == max(
            gpu["hessianSegmentTransientBytes"], gpu["hessianUnifiedTransientBytes"]
        )
        assert regs["hessian_transient"]["bytes"] == gpu["hessianTransientBytes"]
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
        if nb > 0:
            exp_scan_ws = (
                nb * n_polar * cpx
                + nb * n_polar * n_amp * cpx
                + (nb * n_polar * n_amp * 16 if upcast else 0)
                + nb * 8
                + (n_theta * 8 if g == plan["primaryDevice"] and n_theta > 0 else 0)
            )
            assert gpu["scanWorkspaceBytes"] == exp_scan_ws
            assert regs["scan_workspace"]["bytes"] == exp_scan_ws
            assert gpu["scanRuntimeCacheBytes"] > 0
            assert regs["scan_runtime_cache"]["bytes"] == gpu["scanRuntimeCacheBytes"]
        # ---- offset cache 始终计入（n_theta==0 也计入；计划按 layout offsets 尺寸保守）----
        off_g = (
            max(1, len(ev["events_offsets"][g])) + max(1, len(ev["amp_offsets"][g]))
        ) * 4
        assert gpu["runtimeCacheBytes"] >= off_g, (
            f"runtimeCacheBytes 未计入 offset cache（gpu {g}: off={off_g}）"
        )
        assert gpu["scanAmpcalcCacheBytes"] >= off_g, (
            f"scanAmpcalcCacheBytes 未计入 offset cache（gpu {g}: off={off_g}）"
        )
        # ---- batch_api_cache（fit runtime 懒建 batch API；固定 1 GPU/device 0）----
        assert gpu["batchApiMaxEvents"] == batch_api_n
        if g == 0:
            off0 = (
                max(1, len(ev["events_offsets"][0]))
                + max(1, len(ev["amp_offsets"][0]))
            ) * 4
            assert gpu["batchApiAmpcalcCacheBytes"] >= off0, (
                f"batchApiAmpcalcCacheBytes 未计入 offset cache（off={off0}）"
            )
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
                + (_align256(batch_api_n * n_polar * n_amp * cpx) if upcast else 0)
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
                assert gpu[key] == 0, (
                    f"batch_api placement: {key} must be 0 on gpu {g}"
                )
            assert regs["batch_api_cache"]["bytes"] == 0
        # batch_a covers both batch_scan and streaming chunks
        pa = n_polar * n_amp
        assert gpu["batchABytes"] == batch_a_events[g] * pa * elem
    assert plan["totalBytes"] == total
    # placed-only regions
    assert plan["perGpu"][plan["gramDevice"]]["gramBytes"] > 0
    assert plan["perGpu"][0]["batchApiCacheBytes"] > 0
    assert plan["perGpu"][plan["primaryDevice"]]["hessianWorkspaceBytes"] >= 0

    # ---- ledger reconciliation ----
    rows = _row_map(ledger)
    assert len(rows) == n_gpus * len(REGION_NAMES)
    for g, gpu in enumerate(plan["perGpu"]):
        for reg in gpu["regions"]:
            r = rows[(g, reg["name"])]
            assert r["planned"] == reg["bytes"]
            assert r["exact"] == reg["exact"]
            if r["exact"]:
                assert r["recorded"] is True, f"exact region {reg['name']} gpu {g} unrecorded"
                assert r["actual"] == r["planned"]
            elif r["recorded"]:
                assert r["actual"] <= r["planned"], (
                    f"budget overrun {reg['name']} gpu {g}: "
                    f"actual={r['actual']} planned={r['planned']}"
                )
    assert ledger["plannedTotal"] == plan["totalBytes"]
    assert ledger["actualTotal"] == sum(r["actual"] for r in ledger["rows"] if r["recorded"])
    assert ledger["verified"] is True
    return rows


def _expected_recorded_after_init(plan, g):
    """Which regions are recorded right after initialize.

    Phase 2C 复审加固（v2.1/v2.2）：19 个 region 在 init 后全部有记录——未用路径记 0
    （output_full / hessian_transient / scan_workspace / scan_runtime_cache /
    batch_api_cache（懒建），非 primary 的 theta/hessian_workspace，非 gram_device
    的 gram/gram_double），仍由 MemoryLedger::verify 校验 0 <= budget；仅 resident_a
    为 exact。
    """
    return {name: True for name in REGION_NAMES}


@needs_internal
def test_plan_and_ledger_simple(clean_plan_env, make_analysis, dev):
    """simple: plan fields/regions/chunks/placement + exact ledger reconciliation."""
    ana = make_analysis("simple", reuse=False)
    plan = ana._fit_plan()
    ledger = ana._memory_ledger()
    rows = _assert_plan_and_ledger(ana, plan, ledger, expect_streaming=False)

    if ctpwa.backend() == "cpu":
        assert plan["nGpus"] == 1  # CPU backend: single pseudo-device
    n_partials = int(ana.getSLVectors().numel())
    wr, stream, gram = _expected_chunks(plan, n_partials)
    assert plan["writeResultBatchEvents"] == wr
    assert plan["phspStreamBatchEvents"] == stream
    assert plan["phspGramBatchEvents"] == gram
    # 默认 scan chunk 取 min(100000, 已知样本总事件数最大值)：simple 为 10000。
    ev_rows = plan["eventLayout"]["events"]
    max_known_sample = max(
        sum((row[j] if j < len(row) else 0) for row in ev_rows)
        for j in range(3)
    )
    assert plan["batchScanEvents"] == min(100000, max(1, max_known_sample))
    assert plan["earlySlRelease"] is True
    info = ana.getDecayInfo()
    assert plan["nSlPeak"] == info.profile().nSlTotal

    # fresh-initialize recorded pattern
    for g in range(plan["nGpus"]):
        expected = _expected_recorded_after_init(plan, g)
        for name in REGION_NAMES:
            assert rows[(g, name)]["recorded"] is expected[name], (
                f"gpu {g} region {name}: recorded={rows[(g, name)]['recorded']} "
                f"expected={expected[name]}"
            )
    # resident_a is the exact region and was recorded from actual allocations
    for g in range(plan["nGpus"]):
        r = rows[(g, "resident_a")]
        assert r["actual"] == plan["perGpu"][g]["residentABytes"] > 0
    # gram follows plan placement
    gd = plan["gramDevice"]
    assert rows[(gd, "gram")]["actual"] == plan["perGpu"][gd]["gramBytes"]
    assert rows[(gd, "gram_double")]["actual"] == 0
    ana.release()


@needs_internal
def test_plan_with_trans_and_constraints_fix(clean_plan_env, make_analysis, dev):
    """with_trans (early release off) and constraints_fix (partial fix ⇒ keep all)."""
    ana_t = make_analysis("with_trans", reuse=False)
    plan_t = ana_t._fit_plan()
    _assert_plan_and_ledger(ana_t, plan_t, ana_t._memory_ledger(), expect_streaming=False)
    assert plan_t["earlySlRelease"] is False, "trans config must disable early SL release"
    # v2.1 语义修正：keep_slamp 仅来自 CTPWA_KEEP_SLAMP（不随 program 静态早释放
    # 属性置真）；trans 配置的 earlySlRelease=false 由 program 规则决定。
    assert plan_t["policy"]["keepSlamp"] is False
    assert plan_t["nTheta"] == ana_t.getNFreeTheta()
    assert plan_t["nTheta"] > 0
    ana_t.release()

    ana_f = make_analysis("constraints_fix", reuse=False)
    plan_f = ana_f._fit_plan()
    rows_f = _assert_plan_and_ledger(
        ana_f, plan_f, ana_f._memory_ledger(), expect_streaming=False
    )
    # constraints_fix only fixes r1_mass: r1_width still free → both blocks kept,
    # so the SL peak stays at the full table (old precheck test's "partial fix" case).
    assert plan_f["nTheta"] == ana_f.getNFreeTheta()
    assert plan_f["earlySlRelease"] is True
    info_f = ana_f.getDecayInfo()
    assert plan_f["nSlPeak"] == info_f.profile().nSlTotal
    assert rows_f[(0, "sl_table_peak")]["actual"] <= rows_f[(0, "sl_table_peak")]["planned"]
    ana_f.release()


@needs_internal
def test_fix_var_keep_decision_comes_from_parameter_plan(clean_plan_env, tmp_path):
    """Synthetic 2-chain config: fixing all r1 params reduces SL peak and theta.

    Keeps the Phase 2B precheck contract (planCasKeep → n_sl_peak) alive on the
    new plan: without fix_var both chain×JP groups are kept (peak = 2 SL rows);
    with fix_var fixing r1 completely only the r2 group is kept (peak = 1 row).
    """
    def config_text(constraints: str) -> str:
        y = """Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}

Data:
  order: [Kp, Km, eta]
  data: [dat, "./data/test_data.dat"]
  phsp: [dat, "./data/test_phsp.dat"]

DecayChains:
  decay1:
    Jpsi:
      - [eta, R_KK]
      - [Kp, R_Keta]
    R_KK: [Kp, Km]
    R_Keta: [Km, eta]
    intermediates:
      R_KK:
        - [J: 1, P: -1]: [r1]
      R_Keta:
        - [J: 1, P: -1]: [r2]
"""
        if constraints:
            y += "\n" + constraints + "\n"
        y += """
Resonances:
  r1:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
  r2:
    J: 1
    P: -1
    model: BWR
    parameters: [1.55, 0.15]
    free: [0, 1]
"""
        return y

    p_nofix = tmp_path / "nofix.yml"
    p_nofix.write_text(config_text(""), encoding="utf-8")
    p_fix = tmp_path / "fix_all.yml"
    p_fix.write_text(
        config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}"),
        encoding="utf-8",
    )

    ana_nofix = ctpwa.analysis(str(p_nofix))
    try:
        plan_nofix = ana_nofix._fit_plan()
        rows_nofix = _assert_plan_and_ledger(
            ana_nofix, plan_nofix, ana_nofix._memory_ledger(), expect_streaming=False
        )
        assert plan_nofix["nTheta"] == 4
        assert plan_nofix["nSlPeak"] == 2
        plan_nofix_res_a = rows_nofix[(0, "resident_a")]["actual"]
        sl_nofix = rows_nofix[(0, "sl_table_peak")]["actual"]
    finally:
        ana_nofix.release()

    ana_fix = ctpwa.analysis(str(p_fix))
    try:
        plan_fix = ana_fix._fit_plan()
        rows_fix = _assert_plan_and_ledger(
            ana_fix, plan_fix, ana_fix._memory_ledger(), expect_streaming=False
        )
        assert plan_fix["nTheta"] == 2, "fix_var 固定 r1 后只剩 r2 的 mass/width"
        assert plan_fix["nSlPeak"] == 1, "r1 无自由参数 → 其 chain×JP SL 表不再保留"
        # A table size unchanged; SL peak (and its budget) halved.
        assert rows_fix[(0, "resident_a")]["actual"] == plan_nofix_res_a
        assert plan_fix["perGpu"][0]["slTablePeakBytes"] * 2 == (
            plan_nofix["perGpu"][0]["slTablePeakBytes"]
        )
        assert rows_fix[(0, "sl_table_peak")]["actual"] <= plan_fix["perGpu"][0]["slTablePeakBytes"]
        assert rows_fix[(0, "sl_table_peak")]["actual"] < sl_nofix
    finally:
        ana_fix.release()


@needs_internal
def test_plan_free_phsp_streaming_and_write(clean_plan_env, make_analysis, dev, tmp_path):
    """free_phsp: streaming plan, double Gram, streaming chunks, ledger refresh."""
    ana = make_analysis("free_phsp", reuse=False)
    try:
        plan = ana._fit_plan()
        rows = _assert_plan_and_ledger(ana, plan, ana._memory_ledger(), expect_streaming=True)
        assert plan["nTheta"] == 0
        assert plan["earlySlRelease"] is True
        gd = plan["gramDevice"]
        assert rows[(gd, "gram")]["actual"] == plan["perGpu"][gd]["gramBytes"] > 0
        assert rows[(gd, "gram_double")]["actual"] == plan["perGpu"][gd]["gramDoubleBytes"] > 0
        # 复审加固：流式 Gram 构建工作区入账；初始化期的流式 Gram 经
        # evaluateBatchStorage 已建立唯一 scan context 与 chunk batch A。
        assert rows[(gd, "gram_workspace")]["actual"] > 0
        assert rows[(gd, "gram_workspace")]["actual"] <= rows[(gd, "gram_workspace")]["planned"]
        assert rows[(gd, "scan_runtime_cache")]["actual"] > 0
        assert rows[(gd, "scan_runtime_cache")]["actual"] <= rows[(gd, "scan_runtime_cache")]["planned"]
        assert rows[(gd, "batch_a")]["actual"] > 0
        # streaming resident A only holds data+bkg (amp_offsets[1]==0)
        for g in range(plan["nGpus"]):
            assert plan["eventLayout"]["amp_offsets"][g][1] == 0
            assert plan["eventLayout"]["amp_offsets"][g][-1] == (
                plan["perGpu"][g]["nData"] + plan["perGpu"][g]["nBkg"]
            ) * plan["nPolar"] * plan["nAmplitudes"]

        # getNLL with nTheta==0 exercises the double Gram path.
        p = make_params(ana, dev)
        nll = ana.getNLL(p)
        assert torch.isfinite(nll).all()
        rows = _row_map(ana._memory_ledger())
        assert rows[(plan["primaryDevice"], "nll_workspace")]["actual"] > 0
        assert rows[(gd, "gram_double")]["actual"] == plan["perGpu"][gd]["gramDoubleBytes"]

        # writeResult (streaming) — chunk A + streaming output chunk from plan.
        # CTPWA_WR_NO_ERR 是调用期开关（跳过误差块/二次 Hessian）；保留 integrals
        # 开启以同时覆盖 BatchIntegrals 的 scan_workspace / 唯一 scan context 入账。
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        out = tmp_path / "free_phsp_write.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows = _row_map(ana._memory_ledger())
        # 复审加固：全量写出缓冲 + 批扫描 workspace 峰值入账（verify 已通过）。
        for g in range(plan["nGpus"]):
            assert rows[(g, "output_full")]["recorded"] is True
            assert 0 < rows[(g, "output_full")]["actual"] <= rows[(g, "output_full")]["planned"]
            assert rows[(g, "scan_workspace")]["recorded"] is True
            # WR_NO_ERR=1 跳过 MatrixErrors 扫描；free_phsp 无 phsp_truth，
            # integrals 走 Gram 而非 BatchIntegrals → scan_workspace 可为 0
            # （free_phsp 的 scan 峰值入账由 test_p2c_hardening 覆盖）。
            assert rows[(g, "scan_workspace")]["actual"] <= rows[(g, "scan_workspace")]["planned"]
            assert rows[(g, "scan_runtime_cache")]["recorded"] is True
            assert 0 < rows[(g, "scan_runtime_cache")]["actual"] <= rows[(g, "scan_runtime_cache")]["planned"]
        n_partials = int(ana.getSLVectors().numel())
        assert n_partials >= 2
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
            chunk = min(plan["phspStreamBatchEvents"], gpu["nPhsp"])
            if chunk <= 0:
                continue
            # ResultBuilder streaming chunk A
            exp_batch_a = chunk * plan["nPolar"] * plan["nAmplitudes"] * _elem_bytes(plan)
            assert rows[(g, "batch_a")]["actual"] == exp_batch_a
            # output workspace: amp upcast (if hybrid double .so) + total + partial
            exp_out = chunk * 8 + chunk * n_partials * 8
            if _needs_upcast(plan):
                exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
            assert rows[(g, "output_workspace")]["actual"] == exp_out
            assert rows[(g, "output_workspace")]["actual"] <= rows[(g, "output_workspace")]["planned"]

        # writeInterfResult (streaming): output workspace includes chunk_i for pairs.
        interf = tmp_path / "free_phsp_interf.root"
        ana.writeInterfResult(p, str(interf), [[0, 1]])
        assert interf.exists() and interf.stat().st_size > 0
        rows = _row_map(ana._memory_ledger())
        for g in range(plan["nGpus"]):
            # streaming writeInterfResult 不分配全量缓冲；output_full 高水位保持。
            assert rows[(g, "output_full")]["actual"] <= rows[(g, "output_full")]["planned"]
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
            chunk = min(plan["phspStreamBatchEvents"], gpu["nPhsp"])
            if chunk <= 0:
                continue
            exp_out = chunk * 8 + chunk * n_partials * 8 + chunk * 8  # total+partial+1 pair
            if _needs_upcast(plan):
                exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
            assert rows[(g, "output_workspace")]["actual"] == exp_out
            assert rows[(g, "batch_a")]["actual"] == chunk * plan["nPolar"] * plan["nAmplitudes"] * _elem_bytes(plan)
    finally:
        ana.release()


@needs_internal
def test_ledger_refreshes_after_nll_hessian_write(clean_plan_env, make_analysis, dev, tmp_path):
    """eff2: runtime caches/NLL/Hessian/Output actuals are recorded and verified."""
    ana = make_analysis("eff2", reuse=False)
    try:
        plan = ana._fit_plan()
        rows0 = _assert_plan_and_ledger(ana, plan, ana._memory_ledger(), expect_streaming=False)
        p = make_params(ana, dev)

        # --- getNLL: NLL workspace + runtime caches (dF etc.) appear ---
        nll = ana.getNLL(p)
        assert torch.isfinite(nll).all()
        rows1 = _row_map(ana._memory_ledger())
        assert rows1[(plan["primaryDevice"], "nll_workspace")]["actual"] > 0
        assert rows1[(plan["primaryDevice"], "nll_workspace")]["actual"] <= (
            rows1[(plan["primaryDevice"], "nll_workspace")]["planned"]
        )
        for g in range(plan["nGpus"]):
            assert rows1[(g, "runtime_cache")]["actual"] > 0
            assert rows1[(g, "runtime_cache")]["actual"] <= rows1[(g, "runtime_cache")]["planned"]
            # peaks can only grow during the NLL hot path
            assert rows1[(g, "runtime_cache")]["actual"] >= rows0[(g, "runtime_cache")]["actual"]
            assert rows1[(g, "sl_table_peak")]["actual"] >= rows0[(g, "sl_table_peak")]["actual"]
        # nll is repeatable (ledger refresh must not disturb state)
        assert abs(float(ana.getNLL(p).item()) - float(nll.item())) < 1e-12

        # --- getHessian: Hessian workspace actual (primary) recorded ---
        H = ana.getHessian(p)
        n_params = ana.getNParams()
        assert tuple(H.shape) == (n_params, n_params)
        rows2 = _row_map(ana._memory_ledger())
        hidx = (plan["primaryDevice"], "hessian_workspace")
        assert rows2[hidx]["actual"] > 0
        assert rows2[hidx]["actual"] <= rows2[hidx]["planned"]
        # 复审加固：Hessian 调用期瞬态峰值（含 vv/segment/unified 等）入账。
        tidx = (plan["primaryDevice"], "hessian_transient")
        assert rows2[tidx]["recorded"] is True
        assert rows2[tidx]["actual"] > 0
        assert rows2[tidx]["actual"] <= rows2[tidx]["planned"]

        # --- writeResult (resident): output workspace actual from plan chunk ---
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        out = tmp_path / "eff2_write.root"
        ana.writeResult(p, str(out), 0, [], H)
        assert out.exists() and out.stat().st_size > 0
        rows3 = _row_map(ana._memory_ledger())
        n_partials = int(ana.getSLVectors().numel())
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
            assert rows3[(g, "output_full")]["recorded"] is True
            assert 0 < rows3[(g, "output_full")]["actual"] <= rows3[(g, "output_full")]["planned"]
            chunk = min(plan["writeResultBatchEvents"], gpu["nPhsp"])
            if chunk <= 0:
                assert rows3[(g, "output_workspace")]["actual"] == 0
                continue
            exp_out = chunk * 8 + chunk * n_partials * 8
            if _needs_upcast(plan):
                exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
            # only resident ResultBuilder chunks (no interf buffer in writeResult)
            assert rows3[(g, "output_workspace")]["actual"] == exp_out
            assert rows3[(g, "output_workspace")]["actual"] <= rows3[(g, "output_workspace")]["planned"]

        # --- writeInterfResult (resident): same OutputWorkspace t/p chunks ---
        # 驻留模式 writeInterfResult 用瞬态 DevBuffer 而非 OutputWorkspace.chunkInterf；
        # 流式模式才走 chunk_i_（由 free_phsp 测试覆盖 actual == planned）。
        clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
        interf = tmp_path / "eff2_interf.root"
        ana.writeInterfResult(p, str(interf), [[0, 1]])
        assert interf.exists() and interf.stat().st_size > 0
        rows4 = _row_map(ana._memory_ledger())
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
            # resident writeInterfResult 也分配全量结果缓冲：output_full 有记录且不超预算。
            assert rows4[(g, "output_full")]["recorded"] is True
            assert 0 < rows4[(g, "output_full")]["actual"] <= rows4[(g, "output_full")]["planned"]
            chunk = min(plan["writeResultBatchEvents"], gpu["nPhsp"]) if gpu["nPhsp"] > 0 else 0
            if chunk <= 0:
                continue
            exp_out = chunk * 8 + chunk * n_partials * 8
            if _needs_upcast(plan):
                exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
            assert rows4[(g, "output_workspace")]["actual"] == exp_out
            assert rows4[(g, "output_workspace")]["actual"] <= rows4[(g, "output_workspace")]["planned"]

        # State still consistent after writes: NLL same as before.
        assert abs(float(ana.getNLL(p).item()) - float(nll.item())) < 1e-10
    finally:
        ana.release()


@needs_internal
def test_env_chunk_overrides_reflected_in_plan_and_write(clean_plan_env, make_analysis, dev, tmp_path):
    """CTPWA_WR_BATCH / CTPWA_TRUTH_BATCH are read at plan build; chunks follow."""
    clean_plan_env.setenv("CTPWA_WR_BATCH", "1234")
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "321")
    ana = make_analysis("simple", reuse=False)
    try:
        plan = ana._fit_plan()
        assert plan["writeResultBatchEvents"] == 1234
        assert plan["batchScanEvents"] == 321
        rows = _assert_plan_and_ledger(ana, plan, ana._memory_ledger(), expect_streaming=False)

        p = make_params(ana, dev)
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
        out = tmp_path / "env_chunk.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows = _row_map(ana._memory_ledger())
        n_partials = int(ana.getSLVectors().numel())
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
            chunk = min(1234, gpu["nPhsp"])
            if chunk <= 0:
                continue
            exp_out = chunk * 8 + chunk * n_partials * 8
            if _needs_upcast(plan):
                exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
            # actual output workspace proves the plan chunk (1234) drove the write
            assert rows[(g, "output_workspace")]["actual"] == exp_out
            assert rows[(g, "output_workspace")]["actual"] <= rows[(g, "output_workspace")]["planned"]
        # MatrixIntegrator skipped by WR_NO_INTEGRALS: batch A stays at init peak 0
        for g in range(plan["nGpus"]):
            assert rows[(g, "batch_a")]["actual"] == 0
    finally:
        ana.release()


@needs_internal
def test_hessian_chunk_env_overrides_reflected_in_plan_policy_and_ledger(
    clean_plan_env, make_analysis, dev
):
    """CTPWA_HESS_CHUNK / CTPWA_UH_CHUNK 在构造期冻结进 policy/plan 并驱动 Hessian。

    构造期设置 → plan/policy/每卡 chunk 字段一致，getHessian 按计划 chunk 执行且
    hessian_transient 入账 verify；构造后再改 env 不改变 plan（冻结语义）。
    """
    clean_plan_env.setenv("CTPWA_HESS_CHUNK", "1234")
    clean_plan_env.setenv("CTPWA_UH_CHUNK", "2345")
    ana = make_analysis("eff2", reuse=False)
    try:
        plan = ana._fit_plan()
        _assert_plan_and_ledger(ana, plan, ana._memory_ledger(), expect_streaming=False)
        assert plan["hessianSegmentChunkEvents"] == 1234
        assert plan["hessianUnifiedChunkEvents"] == 2345
        assert plan["policy"]["hessianSegmentChunkEvents"] == 1234
        assert plan["policy"]["hessianUnifiedChunkEvents"] == 2345
        for gpu in plan["perGpu"]:
            assert gpu["hessianSegmentChunkEvents"] == 1234
            assert gpu["hessianUnifiedChunkEvents"] == 2345

        p = make_params(ana, dev)
        H = ana.getHessian(p)
        assert tuple(H.shape) == (ana.getNParams(), ana.getNParams())
        rows = _row_map(ana._memory_ledger())
        tidx = (plan["primaryDevice"], "hessian_transient")
        assert rows[tidx]["recorded"] is True
        assert rows[tidx]["actual"] > 0
        assert rows[tidx]["actual"] <= rows[tidx]["planned"]

        # 构造后改 env 不得影响已冻结的 plan/policy。
        clean_plan_env.setenv("CTPWA_HESS_CHUNK", "9999")
        clean_plan_env.setenv("CTPWA_UH_CHUNK", "9999")
        plan2 = ana._fit_plan()
        assert plan2 == plan
    finally:
        ana.release()


@needs_internal
def test_release_clears_plan_and_ledger(clean_plan_env, make_analysis):
    """release(): plan cleared and ledger rows emptied (actuals back to zero)."""
    ana = make_analysis("simple", reuse=False)
    plan = ana._fit_plan()
    assert plan["nGpus"] >= 1 and plan["totalBytes"] > 0
    assert len(ana._memory_ledger()["rows"]) > 0

    ana.release()
    assert ana.isValid() is False

    plan_after = ana._fit_plan()
    ledger_after = ana._memory_ledger()
    assert plan_after["nGpus"] == 0
    assert plan_after["totalBytes"] == 0
    assert plan_after["perGpu"] == []
    assert ledger_after["rows"] == []
    assert ledger_after["plannedTotal"] == 0
    assert ledger_after["actualTotal"] == 0
    assert ledger_after["verified"] is True
    # release is idempotent (destructor calls it again)
    ana.release()
