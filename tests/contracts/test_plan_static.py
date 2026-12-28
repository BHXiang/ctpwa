"""Contracts：ExecutionPlan / MemoryLedger / batch API 静态接线审计。

这些是源码级合同（头文件/实现/接线顺序/已删路径），不跑物理也不依赖重建的
.so；行为/账本对账在 ``tests/scenarios/test_plan_ledger.py``，本文件只保留
"代码管线是否仍按计划接线"的静态断言。公共 helper 来自 ``support.static_audit``。

来源：
  * tests/test_p2c_execution_plan.py 的 8 个静态合同用例；
  * tests/test_p2c_hardening.py 的 5 个静态合同用例 + 混合用例的静态部分
    （env SKIP 不能绕过 query failure/缺失设备）。
"""

from __future__ import annotations

import re

from support.paths import INCLUDE_DIR, REPO_ROOT, SRC_DIR
from support.static_audit import code_of, read_text, squash, strip_comments

REPO = REPO_ROOT
INCLUDE = INCLUDE_DIR
SRC = SRC_DIR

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


def _read(path) -> str:
    return read_text(path)


def _code(path) -> str:
    return code_of(path)


def _app_files():
    return [
        p
        for p in list((INCLUDE / "app").rglob("*")) + list((SRC / "app").rglob("*"))
        if p.is_file()
        and p.suffix in (".h", ".cuh", ".cu", ".cpp")
        and p.name != "main.cu"
    ]


# ===========================================================================
# ExecutionPlan / ledger 管线（原 test_p2c_execution_plan.py 静态 8 例）
# ===========================================================================
def test_initialize_orders_events_plan_precheck_runtime_alloc():
    """EventData → RuntimeEventLayout → plan → precheck → runtime → A/Gram 分配。"""
    raw = _read(SRC / "app" / "Initialize.cu")
    code = squash(strip_comments(raw))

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

    # The precheck failure message reports the plan per-GPU precheck peak
    # (not MemoryLayout and not the region sum).
    assert "fit_plan_.per_gpu" in code and "precheck_peak_bytes()" in code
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
    rb_code = squash(_code(SRC / "app" / "ResultBuilder.cu"))
    assert "ops.write_result_batch_events" in rb_code
    assert "ops.phsp_stream_batch_events" in rb_code
    assert "writeResultWindowEvents" not in rb_code
    assert "PHSP_BATCH" not in rb_code
    assert "cudaMemGetInfo" not in rb_code

    rb_h = squash(_code(INCLUDE / "app" / "ResultBuilder.h"))
    assert "int write_result_batch_events = 0;" in rb_h
    assert "int phsp_stream_batch_events = 0;" in rb_h
    assert "std::vector<ctpwa::WriteMemoryPlan> write_memory_plan;" in rb_h
    assert "std::vector<std::size_t>* output_full_peak_bytes = nullptr;" in rb_h

    aw_code = squash(_code(SRC / "app" / "AnalysisWrite.cu"))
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

    ana_h = squash(_code(INCLUDE / "app" / "Analysis.h"))
    assert "return fit_plan_.phsp_gram_batch_events > 0" in ana_h
    assert "? fit_plan_.phsp_gram_batch_events" in ana_h
    assert "150000" in ana_h, "plan 未建时应保留 150000 fallback（不查空闲显存）"
    assert "cudaMemGetInfo" not in ana_h
    assert "ctpwa::FitExecutionPlan fit_plan_;" in ana_h
    assert "ctpwa::MemoryLedger memory_ledger_;" in ana_h
    assert "const ctpwa::FitExecutionPlan& fitPlan() const" in ana_h
    assert "const ctpwa::MemoryLedger& memoryLedger() const" in ana_h

    # AnalysisMethods: batch scan chunk + batch A allocation + ledger refresh.
    am_code = squash(_code(SRC / "app" / "AnalysisMethods.cu"))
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
    hdr = squash(_code(INCLUDE / "fit" / "BatchIntegrals.h"))
    assert "int batch_size = 0;" in hdr
    src = squash(_code(SRC / "fit" / "BatchIntegrals.cu"))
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
    init_code = squash(_code(SRC / "app" / "Initialize.cu"))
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
    am_code = squash(_code(SRC / "app" / "AnalysisMethods.cu"))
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
    init_code_raw = squash(_code(SRC / "app" / "Initialize.cu"))
    assert "refreshMemoryLedger();" in init_code_raw
    assert "batch_api_cache" in am_code

    # Plan consumer uses plan fields only (no old layout formulas).
    apply_code = squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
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
    hdr = squash(_code(INCLUDE / "device" / "DeviceManager.cuh"))
    assert re.search(r"bool\s+free_memory_known\s*=\s*true;", hdr)
    # 复审加固：已知容量不足仍须 capacity_known/skip_allowed + helper 判定，
    # 以区别于容量未知/查询失败（后者必须报错）。
    assert "bool capacity_known = true;" in hdr
    assert "bool skip_allowed = false;" in hdr
    assert "bool capacity_skip_allowed(const DeviceManager::CapacityResult& result);" in hdr
    assert re.search(
        r"CapacityResult\s+checkCapacity\(\s*const\s+ctpwa::FitExecutionPlan&\s+plan", hdr
    )
    assert "evaluate_plan_capacity(" in hdr

    src = squash(_code(SRC / "device" / "DeviceManager.cu"))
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
# 复审加固静态接线（原 test_p2c_hardening.py 静态 5 例 + 混合用例静态部分）
# ===========================================================================
def test_peak_members_and_ledger_19_regions_wiring_static():
    """Analysis.h 峰值成员、Initialize 清零、release 清空、refresh 记录全部 19 项
    （含第 19 region `batch_api_cache` 的懒建报告接线）。"""
    ana_h = squash(_code(INCLUDE / "app" / "Analysis.h"))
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

    init = squash(_code(SRC / "app" / "Initialize.cu"))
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

    am = squash(_code(SRC / "app" / "AnalysisMethods.cu"))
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
    init_h = squash(_code(SRC / "app" / "Initialize.cu"))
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
    hdr = squash(_code(INCLUDE / "fit" / "BatchIntegrals.h"))
    assert "std::vector<std::size_t>* workspace_peak_bytes = nullptr;" in hdr
    raw_src = _read(SRC / "fit" / "BatchIntegrals.cu")
    src = _code(SRC / "fit" / "BatchIntegrals.cu")
    src_sq = squash(src)
    # RAII 所有者（ws_complex/ws_matrix/ws_upcast/ws_weights）。
    # ws_upcast 缓冲同为 ctComplex：double/hybrid 下是 double2，native float 下是
    # float2（need_upcast=false）；用 cuDoubleComplex 会让 float .so 编译失败。
    assert "ctpwa::DevBuffer<ctComplex>" in src_sq
    assert "ctpwa::DevBuffer<cuDoubleComplex>" not in src_sq
    assert "ctpwa::DevBuffer<double>" in src_sq
    assert "DevBuffer.h" in raw_src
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


def test_precheck_known_insufficient_is_advisory_static():
    """已知容量不足默认提醒继续；容量未知/查询失败仍显式报错。

    CTPWA_SKIP_MEM_CHECK 仅作旧脚本兼容保留；它不再是已知容量不足放行的必要条件。
    """
    init = squash(_code(SRC / "app" / "Initialize.cu"))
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
    # 已知容量不足的默认分支（未设置 SKIP）改为提醒继续，不再硬退出。
    assert "按提醒继续" in fail_block
    assert "input data exceeds device memory" not in fail_block

    dm_h = squash(_code(INCLUDE / "device" / "DeviceManager.cuh"))
    assert "bool capacity_known = true;" in dm_h
    assert "bool skip_allowed = false;" in dm_h
    assert "bool capacity_skip_allowed(const DeviceManager::CapacityResult& result);" in dm_h


def test_new_plan_fields_mirrored_in_fit_plan_dict_static():
    """_fit_plan() 镜像 output_full / gram_workspace / hessian / scan / batch_api / policy 字段。"""
    apply_h = squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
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


def test_skip_mem_check_env_does_not_mask_missing_device_static():
    """CTPWA_SKIP_MEM_CHECK 不得绕过 query failure / 缺失或不可用设备（静态）。

    混合旧用例 ``test_skip_mem_check_env_does_not_mask_missing_device_static_and_behavior``
    的行为部分留在 ``tests/scenarios/test_plan_ledger.py``；这里固定其静态合同：
      * DeviceManager 对缺失/不可用/查询失败一律置 any_unknown → capacity_known=false、
        skip_allowed=false；
      * capacity_skip_allowed 要求 overall==FAIL 且 capacity_known && skip_allowed；
      * Initialize 只有在 known_insufficient && skip_requested 时才放行，且不会把
        capacity_known 改成 true / 不读 total_memory 兜底。
    """
    dm_src = squash(_code(SRC / "device" / "DeviceManager.cu"))
    # 三类 unknown 路径都标记 any_unknown，并在循环后关闭 skip_allowed。
    for marker in (
        'record_fail(i, "(device missing)"',
        'record_fail(i, "(device unavailable)"',
        'record_fail(i, "(free memory query failed)"',
        "any_unknown = true;",
    ):
        assert marker in dm_src, f"DeviceManager.cu missing unknown-capacity path: {marker}"
    assert re.search(
        r"if\s*\(any_unknown\)\s*\{\s*result\.capacity_known\s*=\s*false;\s*"
        r"result\.skip_allowed\s*=\s*false;\s*\}",
        dm_src,
    ), "any_unknown 必须同时关闭 capacity_known 与 skip_allowed"
    assert re.search(
        r"bool\s+capacity_skip_allowed\([^)]*\)\s*\{\s*return\s+"
        r"result\.overall\s*==\s*DeviceManager::CapacityStatus::FAIL\s*&&\s*"
        r"result\.capacity_known\s*&&\s*result\.skip_allowed;\s*\}",
        dm_src,
    ), "capacity_skip_allowed 必须要求 FAIL && capacity_known && skip_allowed"
    # 只有非 unknown 分支才置 capacity_known=true；unknown 分支必须保持 false。
    assert re.search(
        r"if\s*\(any_unknown\)\s*\{\s*result\.capacity_known\s*=\s*false;\s*"
        r"result\.skip_allowed\s*=\s*false;\s*\}\s*else\s*\{\s*"
        r"result\.capacity_known\s*=\s*true;\s*"
        r"result\.skip_allowed\s*=\s*\(result\.overall\s*==\s*"
        r"DeviceManager::CapacityStatus::FAIL\);",
        dm_src,
    ), "仅非 unknown 分支可置 capacity_known=true"

    init = squash(_code(SRC / "app" / "Initialize.cu"))
    # Initialize 不得自行把 capacity_known 翻成 true，也不得回退 total_memory 查询。
    assert "capacity_known = true" not in init
    assert "total_memory" not in init
    # 唯一放行组合：known_insufficient && skip_requested；否则显式抛错。
    assert re.search(
        r"known_insufficient\s*=\s*cap\.capacity_known\s*&&\s*cap\.skip_allowed\s*&&\s*"
        r"capacity_skip_allowed\(cap\)",
        init,
    )
    assert re.search(
        r"if\s*\(known_insufficient\s*&&\s*skip_requested\)", init
    ), "放行必须同时要求 known_insufficient 与 skip_requested"
    assert "else if (!known_insufficient)" in init


def test_getamps_transient_eliminated_and_offset_in_plan_static():
    """getAmps 纯 kernel 发射（无瞬态 alloc/upload）、Runtime 改走 computeBlockAmplitudes。"""
    amp_cu = _read(SRC / "amplitude" / "AmpGen.cu")
    start = amp_cu.index("void AmpCasDecay::getAmps(")
    end = amp_cu.index("void AmpCasDecay::releaseStaticData()", start)
    body = strip_comments(amp_cu[start:end])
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
    rt = squash(_code(SRC / "runtime" / "Runtime.cu"))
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
