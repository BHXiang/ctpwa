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
    "output_workspace",
    "batch_a",
    "scan_workspace",
    "scan_runtime_cache",
    "gram",
    "gram_double",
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

    aw_code = _squash(_code(SRC / "app" / "AnalysisWrite.cu"))
    assert "fit_plan_.phsp_stream_batch_events" in aw_code
    assert "rb_ops.write_result_batch_events = fit_plan_.write_result_batch_events;" in aw_code
    assert "rb_ops.phsp_stream_batch_events = fit_plan_.phsp_stream_batch_events;" in aw_code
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
    assert am_code.count("refreshMemoryLedger();") >= 4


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
        "src/output/OutputWorkspace.cu",
        "src/fit/FullHessian.cu",
        "src/fit/ComputeHessian.cu",
        "src/fit/ComputeResults.cu",
        "src/fit/PhspGram.cu",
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

    # Refresh covers all measurable plan regions.
    am_code = _squash(_code(SRC / "app" / "AnalysisMethods.cu"))
    for region in (
        "resident_a",
        "gram",
        "gram_double",
        "theta",
        "input_weights",
        "sl_table_peak",
        "sl_table_aux",
        "sl_scratch_peak",
        "runtime_cache",
        "nll_workspace",
        "hessian_workspace",
        "output_workspace",
        "batch_a",
    ):
        assert f'"{region}"' in am_code, f"refreshMemoryLedger 未记录 region {region!r}"
    assert "memory_ledger_.verify();" in am_code
    # Unmeasurable transient budget regions stay unrecorded (documented).
    am_raw = _read(SRC / "app" / "AnalysisMethods.cu")
    assert "scan_workspace" in am_raw and "scan_runtime_cache" in am_raw
    # Runtime actuals come from the fit runtime's report methods.
    for method in (
        "fitSlTablePeakBytesPerGpu",
        "fitCasAuxPeakBytesPerGpu",
        "fitSlScratchPeakBytesPerGpu",
        "fitAmpCalcCacheBytesPerGpu",
    ):
        assert f"runtime_->{method}()" in am_code, f"ledger 未读取 {method}"
    assert "nll_ws_->totalBytesPerGpu()" in am_code
    assert "hess_ws_ ? hess_ws_->totalBytes()" in am_code
    assert "->bytes()" in am_code and "out_ws_" in am_code

    # Plan consumer uses plan fields only (no old layout formulas).
    apply_code = _squash(_code(INCLUDE / "app" / "ExecutionPlanApply.h"))
    for needle in (
        "resident_a_bytes",
        "gram_bytes",
        "gram_double_bytes",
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
        # batch_a covers both batch_scan and streaming chunks
        pa = plan["nPolar"] * plan["nAmplitudes"]
        scan_per_gpu = (
            max(1, (plan["batchScanEvents"] + n_gpus - 1) // n_gpus)
            if plan["batchScanEvents"] > 0
            else 0
        )
        stream_gpu = (
            min(plan["phspStreamBatchEvents"], gpu["nPhsp"])
            if (gpu["nPhsp"] > 0 and plan["phspStreamBatchEvents"] > 0)
            else 0
        )
        assert gpu["batchABytes"] == max(scan_per_gpu, stream_gpu) * pa * elem
    assert plan["totalBytes"] == total
    # placed-only regions
    assert plan["perGpu"][plan["gramDevice"]]["gramBytes"] > 0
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
    """Which regions are recorded right after initialize (per plan placement)."""
    recorded = {name: True for name in REGION_NAMES}
    recorded["scan_workspace"] = False
    recorded["scan_runtime_cache"] = False
    recorded["gram"] = g == plan["gramDevice"]
    recorded["gram_double"] = g == plan["gramDevice"]
    recorded["theta"] = g == plan["primaryDevice"]
    recorded["hessian_workspace"] = g == plan["primaryDevice"]
    return recorded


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
        # CTPWA_WR_NO_ERR / NO_INTEGRALS are call-time knobs; keep the test fast.
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
        out = tmp_path / "free_phsp_write.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows = _row_map(ana._memory_ledger())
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

        # --- writeResult (resident): output workspace actual from plan chunk ---
        clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
        out = tmp_path / "eff2_write.root"
        ana.writeResult(p, str(out), 0, [], H)
        assert out.exists() and out.stat().st_size > 0
        rows3 = _row_map(ana._memory_ledger())
        n_partials = int(ana.getSLVectors().numel())
        for g in range(plan["nGpus"]):
            gpu = plan["perGpu"][g]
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
