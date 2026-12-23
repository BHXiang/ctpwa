"""Contracts：写出路径（writeResult / writeInterfResult）的源码级不变量。

保留 3 个静态源审用例（来自 ``tests/test_m2_write_interf.py``）：

  1. ``FitSnapshot`` 是内部 compute 作用域，必须在 ``RootResultWriter`` 构造前关闭；
     两条写出路径都带故障注入点（``CTPWA_TEST_FAIL_WRITE_INTERF/RESULT``）；rootio
     化后正常路径必须在完成日志/``refreshMemoryLedger()`` 之前**显式**调
     ``writer.close()``（幂等、可抛写盘错误；析构只做异常兜底，不作为正常关闭点）。
  2. ``writeInterfResult`` / ``buildFitResult`` 的设备/主机缓冲必须由 RAII 所有者
     （``DevBuffer`` / ``std::vector``）管理，不得出现裸 ``cudaMalloc`` / ``new[]``。
  3. 全量写出缓冲（output_full）入 FitExecutionPlan、峰值上报与 legacy window helper
     的接线：``WriteMemoryPlan`` 为纯 host 视图，``ResultBuilder`` / ``AnalysisWrite``
     只消费计划字节；``OutputWorkspace`` 的 chunk 不再查询空闲显存。

这些是源码/头文件合同，不跑物理、不依赖重建的 .so；行为/账本对账在
``tests/scenarios/test_write_state.py``，故障注入/异常安全在
``tests/functional/test_write_robustness.py``。公共静态 helper 来自
``support.static_audit``。

来源：``tests/test_m2_write_interf.py`` 的 3 个静态用例（保留原名）。
"""

from __future__ import annotations

import re

from support.paths import REPO_ROOT
from support.static_audit import read_repo, squash, strip_comments_and_strings

ANALYSIS_WRITE_CU = "src/app/AnalysisWrite.cu"
RESULT_BUILDER_H = "include/app/ResultBuilder.h"
RESULT_BUILDER_CU = "src/app/ResultBuilder.cu"
WRITE_PLAN_H = "include/output/WriteMemoryPlan.h"
OUTPUT_WORKSPACE_H = "include/output/OutputWorkspace.h"
OUTPUT_WORKSPACE_CU = "src/output/OutputWorkspace.cu"


# ---------------------------------------------------------------------------
# C++ scope helpers（源码级合同局部实现；去注释/屏蔽字符串由 support 提供）
# ---------------------------------------------------------------------------
def _function_body(source: str, sig_regex: str) -> str:
    m = re.search(sig_regex, source)
    assert m, f"function not found: {sig_regex}"
    open_brace = source.index("{", m.end())
    depth = 0
    for i in range(open_brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : i]
    raise AssertionError(f"unbalanced braces for {sig_regex}")


def _brace_stack_at(body: str, pos: int) -> list[int]:
    stack: list[int] = []
    for i, c in enumerate(body):
        if i == pos:
            return stack
        if c == "{":
            stack.append(i)
        elif c == "}":
            if stack:
                stack.pop()
    return stack


def _matching_close(body: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(body)):
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced braces")


# ---------------------------------------------------------------------------
# 1) Compute-stage exception safety: snapshot scope / writer ordering
# ---------------------------------------------------------------------------
def test_write_paths_close_snapshot_before_writer():
    """FitSnapshot is an inner compute scope; Writer is constructed afterwards."""
    raw = read_repo(ANALYSIS_WRITE_CU)
    assert "CTPWA_TEST_FAIL_WRITE_INTERF" in raw
    assert "CTPWA_TEST_FAIL_WRITE_RESULT" in raw
    source = strip_comments_and_strings(raw)
    for sig in (
        r"void\s+analysis::writeInterfResult\s*\(",
        r"void\s+analysis::writeResult\s*\(",
    ):
        body = _function_body(source, sig)
        assert "ctpwa::FitSnapshot" in body, f"{sig}: missing FitSnapshot"
        snap_pos = body.index("ctpwa::FitSnapshot")
        stack = _brace_stack_at(body, snap_pos)
        assert stack, f"{sig}: FitSnapshot must be inside an inner compute scope"
        snap_close = _matching_close(body, stack[-1])
        assert "ctpwa::RootResultWriter" in body, f"{sig}: missing RootResultWriter"
        writer_pos = body.index("ctpwa::RootResultWriter")
        assert snap_close < writer_pos, (
            f"{sig}: FitSnapshot scope must close before RootResultWriter construction"
        )
        assert _brace_stack_at(body, writer_pos) == [], (
            f"{sig}: RootResultWriter must be constructed at function top level, "
            "outside the FitSnapshot scope"
        )
        tail = body[writer_pos:]
        assert "snap." not in tail and "snap_events" not in tail, (
            f"{sig}: snapshot/EventData view still used after Writer construction"
        )


def test_write_paths_explicitly_close_writer_before_log_and_ledger_refresh():
    """rootio 化：写出正常路径显式 close()，且在完成日志 / refreshMemoryLedger() 之前。

    ``ResultWriter::close()`` 是写盘错误的显式上报点（幂等、可抛）；析构只应做异常
    兜底。若把 close 留在析构，写盘失败（满盘、/dev/full、close 阶段 EIO）会被吞掉，
    ``refreshMemoryLedger()``/完成日志也会在文件真正落盘之前执行。这里从源码锁定：

    * 两条写出路径（writeResult / writeInterfResult）都在写完之后显式调
      ``<writer>.close()``；
    * close 位于函数顶层（不在 if/try 分支里，避免异常/条件路径绕过）；
    * close 之后不再调用 writer 的任何 write* 方法（不写已关闭句柄）；
    * close 在 ``refreshMemoryLedger()`` 之前，且在写完之后的任何 ``std::cout``
      完成日志之前；
    * 两处 ``close()`` 调用均未被 try/catch 吞掉（顶层即保证）。
    """
    raw = read_repo(ANALYSIS_WRITE_CU)
    source = strip_comments_and_strings(raw)
    for sig in (
        r"void\s+analysis::writeResult\s*\(",
        r"void\s+analysis::writeInterfResult\s*\(",
    ):
        body = _function_body(source, sig)
        m = re.search(r"RootResultWriter\s+(\w+)\s*\(", body)
        assert m, f"{sig}: RootResultWriter construction not found"
        writer = m.group(1)
        writer_pos = m.start()
        close_re = re.compile(rf"\b{re.escape(writer)}\s*\.\s*close\s*\(\s*\)")
        close_hits = list(close_re.finditer(body))
        assert close_hits, (
            f"{sig}: normal write path must explicitly call {writer}.close() "
            "(rootio close reports flush/write errors; destructor is fallback only)"
        )
        close_pos = close_hits[0].start()
        assert close_pos > writer_pos, f"{sig}: close() appears before writer construction"
        assert _brace_stack_at(body, close_pos) == [], (
            f"{sig}: {writer}.close() must be on the normal top-level path (not inside "
            "if/try/loop), otherwise write errors can be skipped or swallowed"
        )
        # close 必须在写完之后：至少有一次 writer.write*，且最后一次在 close 之前。
        write_re = re.compile(rf"\b{re.escape(writer)}\s*\.\s*(write\w+)\s*\(")
        write_hits = list(write_re.finditer(body))
        assert write_hits, f"{sig}: no {writer}.write* calls found"
        last_write_pos = max(h.start() for h in write_hits)
        assert close_pos > last_write_pos, (
            f"{sig}: {writer}.close() occurs before the last write"
            f" ({write_hits[-1].group(1)}); no writes may follow close()"
        )
        # close 之后不得再有 writer.write*（防止写已关闭句柄）。
        late_writes = [h.group(1) for h in write_hits if h.start() > close_pos]
        assert not late_writes, (
            f"{sig}: writer methods called after close(): {late_writes}"
        )
        # 显式 close 必须先于 refreshMemoryLedger()（账本在 close 之后才反映真实落盘）。
        ledger_hits = list(re.finditer(r"\brefreshMemoryLedger\s*\(\s*\)", body))
        assert ledger_hits, f"{sig}: refreshMemoryLedger() call not found"
        first_ledger = ledger_hits[0].start()
        assert close_pos < first_ledger, (
            f"{sig}: {writer}.close() must precede refreshMemoryLedger()"
        )
        # 完成日志（std::cout）在 close 之后：失败时不会先打印成功信息。
        cout_hits = list(re.finditer(r"\bstd::cout\b", body))
        early_cout = [h for h in cout_hits if writer_pos < h.start() < close_pos]
        assert not early_cout, (
            f"{sig}: std::cout completion log printed before {writer}.close(); "
            "write/close errors would be reported after success output"
        )


def test_write_paths_use_raii_device_buffers():
    """writeInterfResult / ResultBuilder own device memory via RAII (no raw alloc/free)."""
    write_src = strip_comments_and_strings(read_repo(ANALYSIS_WRITE_CU))
    interf_body = _function_body(write_src, r"void\s+analysis::writeInterfResult\s*\(")
    assert "DevBuffer<" in interf_body, "writeInterfResult should use DevBuffer RAII"
    assert "cudaMalloc" not in interf_body and "cudaFree" not in interf_body, (
        "writeInterfResult must not use raw cudaMalloc/cudaFree (use DevBuffer/"
        "OutputWorkspace RAII)"
    )
    assert "new double[" not in interf_body, (
        "writeInterfResult must own host buffers via std::vector RAII"
    )

    rb_src = strip_comments_and_strings(read_repo(RESULT_BUILDER_CU))
    rb_body = _function_body(rb_src, r"FitResult\s+buildFitResult\s*\(")
    assert "DevBuffer<" in rb_body and "DeviceMomentaList" in rb_body, (
        "ResultBuilder should manage per-GPU buffers / momenta via RAII"
    )
    assert "cudaMalloc" not in rb_body and "cudaFree" not in rb_body, (
        "buildFitResult must not use raw cudaMalloc/cudaFree (RAII owners only)"
    )
    assert "new double[" not in rb_body and "delete[]" not in rb_body, (
        "buildFitResult must own host temp buffers via std::vector RAII"
    )


# ---------------------------------------------------------------------------
# 2) Full output buffers planned peak + legacy window helper
# ---------------------------------------------------------------------------
def test_write_full_output_buffers_planned_peak_and_legacy_window():
    """Phase 2C 复审加固：全量写出缓冲入计划 / 峰值上报 / legacy window helper。

    Static contract only (no rebuilt .so): ResultBuilder/AnalysisWrite consume the
    FitExecutionPlan output_* bytes through the pure-host ``WriteMemoryPlan``
    view; ``writeResultWindowEvents`` is a legacy static/env helper with no
    free-memory query (chunks come from the plan only).
    """
    # 1) WriteMemoryPlan: pure host view (ResultBuilder must not depend on runtime
    #    headers); carries the per-GPU output_* fields + full_bytes + misc口径.
    assert (REPO_ROOT / WRITE_PLAN_H).exists(), "include/output/WriteMemoryPlan.h missing"
    wmp = read_repo(WRITE_PLAN_H)
    for field in (
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_interf_total_bytes",
        "output_interf_partial_bytes",
        "output_interf_pairs_bytes",
        "output_interf_upcast_bytes",
        "output_misc_bytes",
        "full_bytes",
    ):
        assert field in wmp, f"WriteMemoryPlan missing field {field!r}"
    for forbidden in ("#include <runtime/", "#include <ExecutionPlan.h>",
                      "#include <app/", "#include <Analysis.h>"):
        assert forbidden not in wmp, f"WriteMemoryPlan must stay pure host: {forbidden}"
    assert "updateObservedPeak" in wmp
    assert "writeResultObservedMiscBytes" in wmp
    assert "writeInterfObservedMiscBytes" in wmp

    # 2) ResultBuilder: plan-driven full buffers + momenta + output_full peak.
    rb_h_raw = read_repo(RESULT_BUILDER_H)
    assert "#include <WriteMemoryPlan.h>" in rb_h_raw
    rb_h = squash(strip_comments_and_strings(rb_h_raw))
    assert "std::vector<ctpwa::WriteMemoryPlan> write_memory_plan;" in rb_h
    assert "std::vector<std::size_t>* output_full_peak_bytes = nullptr;" in rb_h
    rb = squash(strip_comments_and_strings(read_repo(RESULT_BUILDER_CU)))
    for token in (
        "ops.write_memory_plan",
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_misc_bytes",
        "outputPlanMismatch",
        "throw std::runtime_error",
        "writeResultObservedMiscBytes",
        "updateObservedPeak(ops.output_full_peak_bytes",
    ):
        assert token in rb, f"ResultBuilder.cu missing {token!r}"
    assert (
        "convertToLorentzVectors((*ctx.Vp4_all), particleToIndex, &momenta_bytes_per_gpu)"
        in rb
    ), "ResultBuilder must pass planned momenta bytes to convertToLorentzVectors"
    # 四动量计划口径必须是全部样本（nPhsp+nData+nBkg），不得按 n_phsp 推导。
    assert "n_total_events" in rb
    assert "n_phsp * n_particles" not in rb and "n_phsp*n_particles" not in rb

    # 3) AnalysisWrite: inject plan into ResultBuilderOps; writeInterfResult resident
    #    allocates full-size buffers by plan bytes and reports the peak.
    aw_raw = read_repo(ANALYSIS_WRITE_CU)
    aw = squash(strip_comments_and_strings(aw_raw))
    for token in (
        "rb_ops.write_memory_plan",
        "rb_ops.output_full_peak_bytes = &output_full_peak_bytes_;",
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_interf_total_bytes",
        "output_interf_partial_bytes",
        "output_interf_pairs_bytes",
        "output_interf_upcast_bytes",
        "output_misc_bytes",
        "output_full_bytes",
        "interfPlanMismatch",
        "writeInterfObservedMiscBytes",
        "updateObservedPeak(&output_full_peak_bytes_",
        "fit_plan_.per_gpu",
        "throw std::runtime_error",
    ):
        assert token in aw, f"AnalysisWrite.cu missing {token!r}"
    interf_body = squash(_function_body(
        strip_comments_and_strings(aw_raw),
        r"void\s+analysis::writeInterfResult\s*\(",
    ))
    assert "interf_needs_upcast" in interf_body
    assert "gpu_plan.output_interf_upcast_bytes / sizeof(ctComplex)" in interf_body, (
        "d_amp_dbl must be allocated by planned upcast bytes (0 -> no alloc)"
    )
    assert "gpu_plan.output_interf_pairs_bytes / sizeof(double)" in interf_body

    # 4) OutputWorkspace: chunk buffers are plan-driven only; legacy window helper
    #    is pure static/env arithmetic (no free-memory query).
    ow_h_raw = read_repo(OUTPUT_WORKSPACE_H)
    assert "FitExecutionPlan" in ow_h_raw and "唯一来源" in ow_h_raw
    assert "legacy" in ow_h_raw.lower() and "deprecated" in ow_h_raw.lower()
    ow_cu_raw = read_repo(OUTPUT_WORKSPACE_CU)
    ow_cu = strip_comments_and_strings(ow_cu_raw)
    assert "query_device_memory" not in ow_cu, (
        "OutputWorkspace must not narrow chunks by free memory (plan is the only source)"
    )
    assert "cudaMemGetInfo" not in ow_cu
    assert "Backend.h" not in ow_cu_raw
    assert "CTPWA_WR_BATCH" in ow_cu_raw
    assert "static_cap_bytes" in ow_cu
    assert "2000" in ow_cu
