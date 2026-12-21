"""运行时层静态合同：依赖方向、owning 契约、无单例、共享不可变与计划层边界。

来源：``tests/test_runtime_boundaries.py`` 的 27 个静态 include/依赖/源码审计用例
（保留原测试名）；6 个行为/API 窄面用例移到
``tests/functional/test_runtime_api.py``。

审计内容：
- 模型层（config / model）不得依赖 runtime 或 analysis/app；
- runtime 公共头与实现不得依赖 analysis/app、EventLayout 或数据读取（DataReader）；
- ResultBuilder / PhspGramBuild 不得反向依赖 runtime 或 Analysis.h；
- runtime 公共头不暴露设备/workspace 句柄；AmpEvaluator 为 unique_ptr<Impl> owning，
  不出现 shared_ptr<AmplitudeRuntime>；
- runtime 源码实际消费 BatchExecutionPlan 的字节/偏移/workspace 布局字段，且不存在
  第二套 workspace 布局公式或 ``std::max`` 兜底；
- Fit/Resident 计划层、MemoryLedger、DeviceManager B3 容量查询与 RuntimeSpec
  绑定的静态接线；
- AmpProgram 预计算 SL 组合/置换拓扑被运行时透传消费；
- AmplitudeRuntime/makeRuntime 在 Python docstring 中是内部/不稳定测试 API。

静态 helper 统一来自 ``support.static_audit``；本文件不导入 ctpwa 编译模块。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from support.paths import INCLUDE_DIR, REPO_ROOT, SRC_DIR
from support.static_audit import (
    code_of,
    includes,
    norm_include,
    rel_repo_path,
    transitive_reaches,
)

# 应用/数据读取层（runtime 与模型层都不得反向依赖）。
_APP_DATA_TARGETS = (
    "include/app/Analysis.h",
    "include/app/EventLayout.h",
    "include/io/DataReader.h",
)
# AmpGen/设备资源属于 runtime 实现内部；公共 runtime 头不得依赖它们。
_RUNTIME_HEADER_FORBIDDEN_TARGETS = _APP_DATA_TARGETS + (
    "include/amplitude/AmpGen.cuh",
    "include/device/DevBuffer.h",
    "include/device/MultiGpuStorage.h",
    "include/device/DeviceManager.cuh",
)
_RUNTIME_HEADER_FORBIDDEN_BASENAMES = {
    "Analysis.h",
    "EventLayout.h",
    "DataReader.h",
    "IntensityEvaluator.h",
    "AmpGen.cuh",
    "DevBuffer.h",
    "MultiGpuStorage.h",
    "DeviceManager.cuh",
    "ToyMC.h",
    "PhaseSpace.cuh",
}
_RUNTIME_SOURCE_FORBIDDEN_TARGETS = _APP_DATA_TARGETS
_RUNTIME_SOURCE_FORBIDDEN_BASENAMES = {
    "Analysis.h",
    "AnalysisMethods.cu",
    "Initialize.cu",
    "EventLayout.h",
    "DataReader.h",
}
_RUNTIME_SOURCE_FORBIDDEN_TEXT = (
    r"\banalysis\s*::",
    r"\breadMomentaFromDat\b",
    r"\breadMomentaFromRoot\b",
    r"\breadWeightsFromFile\b",
    r"\bDataReader\b",
    r"\bEventLayout\b",
    r"\bVp4_all\b",
    r"\bdata_files\b",
)

_MODEL_FILES = [
    "include/config/Info.cuh",
    "include/config/ParameterPlan.cuh",
    "include/config/Config.cuh",
    "include/model/Resonance.cuh",
    "include/model/CustomExpr.cuh",
    "src/config/Info.cu",
    "src/config/ParameterPlan.cu",
    "src/config/Config.cu",
    "src/model/Resonance.cu",
    "src/model/CustomExpr.cu",
]
_RUNTIME_HEADER_RELS = (
    "include/runtime/ExecutionPlan.h",
    "include/runtime/MemoryLedger.h",
    "include/runtime/AmpProgram.h",
    "include/runtime/Runtime.h",
)
_MODEL_FORBIDDEN_TARGETS = _RUNTIME_HEADER_RELS + ("include/app/Analysis.h",)
_MODEL_FORBIDDEN_TEXT = (
    r"\bRuntimeBuilder\b",
    r"\bAmpEvaluator\b",
    r"\bAmplitudeRuntime\b",
    r"\bRuntimeSpec\b",
    r"\bBatchExecutionPlan\b",
    r"\bAmpProgram\b",
    r"\bExecutionPlan\b",
)
_HELPER_FILES = [
    "include/app/ResultBuilder.h",
    "include/fit/PhspGramBuild.h",
    "src/app/ResultBuilder.cu",
    "src/fit/PhspGramBuild.cu",
]
_HELPER_FORBIDDEN_TARGETS = _RUNTIME_HEADER_RELS + ("include/app/Analysis.h",)


# ---------------------------------------------------------------------------
# 本地文件清单 helper（源码集合动态发现）
# ---------------------------------------------------------------------------

def _runtime_sources() -> list[str]:
    out: list[str] = []
    rdir = SRC_DIR / "runtime"
    if rdir.is_dir():
        for p in sorted(rdir.rglob("*")):
            if p.is_file() and p.suffix in (".cu", ".cpp"):
                out.append(rel_repo_path(p))
    return out


def _runtime_all_files() -> list[str]:
    out = [
        "include/runtime/ExecutionPolicy.h",
        "include/runtime/ExecutionPlan.h",
        "include/runtime/MemoryLedger.h",
        "include/runtime/AmpProgram.h",
        "include/runtime/Runtime.h",
    ]
    out.extend(_runtime_sources())
    return out


# ---------------------------------------------------------------------------
# 1) runtime 公共头：host-only，不依赖 analysis/app/数据读取/设备资源
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rel", _RUNTIME_HEADER_RELS)
def test_runtime_headers_do_not_depend_on_analysis_app_or_data_io(rel):
    path = REPO_ROOT / rel
    assert path.exists(), f"缺少 {rel}"
    incs = includes(path)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad_direct = [
        i for i in incs
        if Path(norm_include(i)).name in _RUNTIME_HEADER_FORBIDDEN_BASENAMES
        or norm_include(i).startswith("app/")
        or norm_include(i).startswith("analysis/")
    ]
    assert not bad_direct, f"{rel} 直接依赖了应用/数据/设备实现头: {bad_direct}"
    for target in _RUNTIME_HEADER_FORBIDDEN_TARGETS:
        chain = transitive_reaches(rel, target)
        assert chain is None, f"{rel} 传递依赖到 {target}: {' -> '.join(chain or [])}"


# ---------------------------------------------------------------------------
# 2) runtime 实现：不依赖 analysis/app、不读数据、不复用 Analysis 编排
# ---------------------------------------------------------------------------

def test_runtime_sources_do_not_depend_on_analysis_or_data_io():
    sources = _runtime_sources()
    assert sources, "缺少 src/runtime/*.cu 实现（运行时层）"
    for rel in sources:
        path = REPO_ROOT / rel
        incs = includes(path)
        assert incs, f"{rel} 没有任何 include，扫描失败"
        bad_direct = [
            i for i in incs
            if Path(norm_include(i)).name in _RUNTIME_SOURCE_FORBIDDEN_BASENAMES
            or norm_include(i).startswith("app/")
            or norm_include(i).startswith("analysis/")
        ]
        assert not bad_direct, f"{rel} 依赖了 analysis/app/数据读取层: {bad_direct}"
        for target in _RUNTIME_SOURCE_FORBIDDEN_TARGETS:
            chain = transitive_reaches(rel, target)
            assert chain is None, f"{rel} 传递依赖到 {target}: {' -> '.join(chain or [])}"
        code = code_of(path)
        hits = [pat for pat in _RUNTIME_SOURCE_FORBIDDEN_TEXT if re.search(pat, code)]
        assert not hits, f"{rel} 含 analysis/数据读取符号: {hits}"


def test_runtime_sources_consume_batch_execution_plan():
    """runtime 的 batch 尺寸/字节/布局来自 BatchExecutionPlan，不另算一套。"""
    sources = _runtime_sources()
    assert sources, "缺少 src/runtime/*.cu 实现"
    all_code = "\n".join(code_of(REPO_ROOT / rel) for rel in sources)
    assert "resolveRuntimeSpec" in all_code, "runtime 未通过 resolveRuntimeSpec 解析 RuntimeSpec"
    assert "buildBatchExecutionPlan" in all_code, "runtime 未使用 buildBatchExecutionPlan"

    runtime_impl_code = "\n".join(
        code_of(REPO_ROOT / rel) for rel in sources if "AmplitudeRuntime" in code_of(REPO_ROOT / rel)
    )
    assert runtime_impl_code, "找不到 AmplitudeRuntime 实现"
    assert "buildBatchExecutionPlan" in runtime_impl_code, (
        "AmplitudeRuntime 实现未调用 buildBatchExecutionPlan"
    )
    # A/强度/workspace 的尺寸字段必须来自计划结构。
    assert re.search(r"\b(amp_table_bytes|amp_bytes_per_gpu)\b", runtime_impl_code), (
        "runtime 未使用 plan 的 A 表字节字段"
    )
    assert re.search(r"\b(intensity_bytes|intensity_bytes_per_gpu)\b", runtime_impl_code), (
        "runtime 未使用 plan 的强度输出字节字段"
    )
    assert re.search(r"\bworkspace_bytes_per_gpu\b", runtime_impl_code), (
        "runtime 未使用 plan 的 workspace 预算字段"
    )
    assert re.search(r"\bworkspace_bytes\b", runtime_impl_code), (
        "runtime 未使用 plan 的 workspace 总预算字段"
    )
    assert re.search(r"\bworkspace_layouts_per_gpu\b", runtime_impl_code), (
        "runtime 未使用 plan 的 workspace 布局字段"
    )
    assert re.search(r"\b(events_offsets|amp_offsets)\b", runtime_impl_code), (
        "runtime 未使用 plan 的 batch 偏移字段"
    )


def test_workspace_layout_has_single_plan_source_no_runtime_formula():
    """workspace 布局只在 ExecutionPlan 计算；runtime 只消费、无第二公式/兜底。"""
    plan_h = code_of(INCLUDE_DIR / "runtime" / "ExecutionPlan.h")
    plan_cu = code_of(SRC_DIR / "runtime" / "ExecutionPlan.cu")
    runtime_cu = code_of(SRC_DIR / "runtime" / "Runtime.cu")

    # 计划层公共类型：host WorkspaceLayout + per-GPU layouts（无设备句柄）。
    assert re.search(r"\bstruct\s+WorkspaceLayout\b", plan_h), (
        "ExecutionPlan.h 缺少 host WorkspaceLayout"
    )
    m_wl = re.search(r"struct\s+WorkspaceLayout\s*\{(.*?)\};", plan_h, flags=re.S)
    assert m_wl, "ExecutionPlan.h 中找不到 WorkspaceLayout 定义"
    for field in ("theta_off", "v_ext_off", "upcast_off", "total"):
        assert re.search(rf"\b{field}\b\s*=", m_wl.group(1)), (
            f"WorkspaceLayout 缺少字段 {field}"
        )
    assert re.search(
        r"\bstd::vector\s*<\s*WorkspaceLayout\s*>\s+workspace_layouts_per_gpu\b", plan_h
    ), "BatchExecutionPlan 缺少 workspace_layouts_per_gpu"

    # 布局/预算只在 ExecutionPlan.cu 计算：workspace = theta + v_ext + upcast；
    # 不再为未使用的 intensity/offsets 尾部区域预留预算（intensity 是独立输出预算）。
    for region in ("theta_region", "vector_region", "upcast_region"):
        assert region in plan_cu, f"ExecutionPlan.cu 缺少 workspace 区域 {region}"
    for removed in ("intensity_region", "offsets_region"):
        assert removed not in plan_cu, (
            f"ExecutionPlan.cu 仍为未使用的 {removed} 预留 workspace（应删除）"
        )
    for off in ("theta_off", "v_ext_off", "upcast_off"):
        assert re.search(rf"layout\.{off}\s*=", plan_cu), (
            f"ExecutionPlan.cu 未填 workspace offset {off}"
        )
    assert re.search(r"layout\.total\s*=\s*layout\.upcast_off\s*\+\s*upcast_region", plan_cu), (
        "ExecutionPlan.cu 的 workspace total 应仅为 theta+v_ext+upcast 三区之和"
    )
    assert re.search(r"workspace_layouts_per_gpu\[[^\]]+\]\s*=\s*layout\b", plan_cu), (
        "ExecutionPlan.cu 未把布局填入 plan.workspace_layouts_per_gpu"
    )
    assert re.search(r"workspace_bytes_per_gpu\[[^\]]+\]\s*=\s*layout\.total\b", plan_cu), (
        "ExecutionPlan.cu 未令 workspace_bytes_per_gpu == layout.total"
    )
    assert re.search(r"workspace_bytes\s*\+=\s*layout\.total\b", plan_cu), (
        "ExecutionPlan.cu 未令 workspace_bytes == Σ layout.total"
    )

    # Runtime 不再有第二套布局公式 / 对齐 helper / max 兜底。
    for forbidden in (
        "make_workspace_layout", "kWorkspaceAlign", "align_up",
        "struct WorkspaceLayout", "theta_region", "vector_region", "upcast_region",
        "intensity_region", "offsets_region",
    ):
        assert forbidden not in runtime_cu, (
            f"Runtime.cu 仍出现第二套 workspace 布局痕迹: {forbidden}"
        )
    assert not re.search(r"std::max\s*\([^;]*workspace_bytes", runtime_cu), (
        "Runtime.cu 仍用 std::max 兜底 workspace 分配（应直接消费 plan.workspace_bytes*）"
    )

    # validate_plan 只校验计划字段自洽，不重算布局；allocate_buffers 直接消费计划字节/布局。
    assert "workspace_layouts_per_gpu" in runtime_cu
    assert re.search(r"workspace_layouts_per_gpu\.size\(\)\s*!=\s*ng", runtime_cu), (
        "validate_plan 未校验 per-GPU workspace 布局数量"
    )
    assert re.search(r"layout\.total\s*!=\s*plan\.workspace_bytes_per_gpu", runtime_cu), (
        "validate_plan 未校验 layout.total == plan.workspace_bytes_per_gpu"
    )
    assert re.search(r"ws_layouts\s*=\s*plan\.workspace_layouts_per_gpu\b", runtime_cu), (
        "allocate_buffers 未从 plan.workspace_layouts_per_gpu 存储 ws_layouts"
    )
    assert re.search(r"ws_bytes\s*=\s*plan\.workspace_bytes_per_gpu\[gi\]", runtime_cu), (
        "allocate_buffers 未直接按 plan.workspace_bytes_per_gpu 分配 workspace"
    )
    # 实际消费计划给出的 offsets（theta / v_ext / upcast）。
    for off in ("theta_off", "v_ext_off", "upcast_off"):
        assert re.search(rf"\.{off}\b", runtime_cu), (
            f"Runtime.cu 未消费 plan 的 workspace offset {off}"
        )


# ---------------------------------------------------------------------------
# 2b) Fit/Resident 计划层、MemoryLedger、B3 与 RuntimeSpec 迁移
# ---------------------------------------------------------------------------

def test_fit_plan_layer_and_memory_ledger_are_host_only():
    """Fit/Resident 计划层：ExecutionPolicy / ExecutionPlan / MemoryLedger 纯 host、只声明。"""
    plan_h = code_of(INCLUDE_DIR / "runtime" / "ExecutionPlan.h")
    ledger_h = code_of(INCLUDE_DIR / "runtime" / "MemoryLedger.h")
    policy_h = code_of(INCLUDE_DIR / "runtime" / "ExecutionPolicy.h")
    plan_cu = code_of(SRC_DIR / "runtime" / "ExecutionPlan.cu")
    runtime_cu = code_of(SRC_DIR / "runtime" / "Runtime.cu")

    forbidden = {
        "torch/types.h", "torch/extension.h", "cuda_runtime.h", "cublas_v2.h",
        "AmpGen.cuh", "DevBuffer.h", "MultiGpuStorage.h", "DeviceManager.cuh",
        "Analysis.h", "EventLayout.h", "DataReader.h",
    }
    for rel, code in (
        ("include/runtime/ExecutionPolicy.h", policy_h),
        ("include/runtime/ExecutionPlan.h", plan_h),
        ("include/runtime/MemoryLedger.h", ledger_h),
    ):
        incs = includes(REPO_ROOT / rel)
        bad = [
            i for i in incs
            if Path(norm_include(i)).name in forbidden
            or norm_include(i).startswith(("app/", "amplitude/"))
        ]
        assert not bad, f"{rel} 含禁用依赖: {bad}"

    # 计划层类型/函数/字段齐全
    for tok in (
        "RuntimeMode", "RuntimeEventLayout", "RegionBudget", "GpuMemoryPlan",
        "FitExecutionPlan", "buildFitExecutionPlan", "splitEventsAcrossGpus",
        "makeRuntimeEventLayout",
    ):
        assert re.search(rf"\b{tok}\b", plan_h), f"ExecutionPlan.h 缺少 {tok}"
    for field in (
        "resident_a_bytes", "sl_table_peak_bytes", "runtime_cache_bytes",
        "nll_workspace_bytes", "hessian_workspace_bytes", "output_workspace_bytes",
        "batch_a_bytes", "scan_workspace_bytes", "gram_bytes", "gram_double_bytes",
        # 写出全量 / Gram 工作区 / Hessian 瞬态 / scan breakdown / 配置粒子数
        "hessian_transient_bytes", "hessian_segment_transient_bytes",
        "hessian_unified_transient_bytes", "hessian_segment_chunk_events",
        "hessian_unified_chunk_events",
        "output_particles", "output_result_final_bytes", "output_result_partial_bytes",
        "output_momenta_bytes", "output_interf_total_bytes",
        "output_interf_partial_bytes", "output_interf_pairs_bytes",
        "output_interf_upcast_bytes", "output_misc_bytes", "output_full_bytes",
        "gram_resident_workspace_bytes", "gram_stream_workspace_bytes",
        "gram_workspace_bytes",
        "scan_ampcalc_cache_bytes", "scan_sl_peak_bytes", "scan_sl_aux_bytes",
        "scan_sl_scratch_bytes", "scan_reduce_scratch_bytes",
        # batch API 缓存（懒建；仅 device 0 非零）
        "batch_api_max_events", "batch_api_ampcalc_cache_bytes",
        "batch_api_sl_peak_bytes", "batch_api_sl_aux_bytes",
        "batch_api_sl_scratch_bytes", "batch_api_a_bytes",
        "batch_api_workspace_bytes", "batch_api_output_bytes",
        "batch_api_cache_bytes",
    ):
        assert field in plan_h, f"GpuMemoryPlan 缺少字段 {field}"
    for field in (
        "batch_scan_events", "phsp_gram_batch_events", "phsp_stream_batch_events",
        "write_result_batch_events", "primary_device", "gram_device",
        "early_sl_release", "phsp_freed", "per_gpu",
        "policy", "n_config_particles", "n_partials", "n_sl_full_rows",
        "hessian_segment_chunk_events", "hessian_unified_chunk_events",
        "hessian_uh_sum_nt", "hessian_uh_sum_nt_pol",
        "hessian_uh_sum_nsl_npr_nsigma", "hessian_uh_sum_nres",
        "batch_api_max_events",
    ):
        assert field in plan_h, f"FitExecutionPlan 缺少字段 {field}"
    assert re.search(r"std::vector\s*<\s*RegionBudget\s*>\s+regions", plan_h)
    # 冻结策略头：纯 host、字段齐全、executionPolicyFromEnv 签名。
    assert "#include <cstdint>" in policy_h
    for field in (
        "jit", "prop6", "kin", "static_factors", "keep_slamp", "ad", "lift",
        "lift_grad", "bwr_spec", "hess_fast", "sl_batch_bytes",
        "hessian_segment_chunk_events", "hessian_unified_chunk_events",
    ):
        assert re.search(rf"\b{field}\b", policy_h), f"ExecutionPolicy 缺少 {field}"
    assert "ExecutionPolicy executionPolicyFromEnv();" in policy_h
    assert "ExecutionPolicy executionPolicyFromEnv(int max_known_sample_events);" in policy_h
    # keep_slamp 语义必须是 env-only（CTPWA_KEEP_SLAMP）；不得与 program 的
    # earlyStaticSLReleaseEnabled 取 OR（trans 只关闭逐 JP 早释放）。
    assert "keep_slamp = policy.keep_slamp ||" not in policy_h

    # MemoryLedger 接口齐全（host-only header）
    for tok in (
        "struct MemoryLedgerRow", "class MemoryLedger", "void record(",
        "void verify()", "to_rows()", "plannedTotal()", "actualTotal()",
        "MemoryLedger(const FitExecutionPlan&",
    ):
        assert tok in ledger_h, f"MemoryLedger.h 缺少 {tok}"

    # 计划层无 virtual dispatch（逐事件热路径/计划结构均不引入虚函数）
    for code in (plan_h, ledger_h, plan_cu):
        assert "virtual" not in code, "计划层不得引入 virtual dispatch"
    # 无独立 EventLayout token（RuntimeEventLayout 合法）
    for rel in (
        "include/runtime/ExecutionPlan.h",
        "include/runtime/MemoryLedger.h",
        "src/runtime/ExecutionPlan.cu",
    ):
        assert not re.search(r"\bEventLayout\b", code_of(REPO_ROOT / rel)), (
            f"{rel} 出现独立 EventLayout token（应使用 RuntimeEventLayout）"
        )
    # 布局/对齐/公式只在 ExecutionPlan.cu 计算；头里只声明。
    assert "align256" not in plan_h and "align256" not in ledger_h
    assert "align256" in plan_cu
    assert not re.search(r"\)\s*(?:const\s*)?\{", plan_h)
    # regions 名称与字节必须由计划层唯一给出
    for name in (
        "resident_a", "sl_table_peak", "sl_table_aux", "sl_scratch_peak",
        "runtime_cache", "nll_workspace", "hessian_workspace",
        "hessian_transient", "output_workspace", "output_full", "batch_a",
        "scan_workspace", "scan_runtime_cache", "batch_api_cache", "gram",
        "gram_double", "gram_workspace", "input_weights", "theta",
    ):
        assert f'"{name}"' in plan_cu, f"ExecutionPlan.cu 缺少 region {name}"
    # 19 regions 固定顺序（batch_api_cache 在 scan_runtime_cache 之后、gram 之前）。
    assert "kRegionOrder[19]" in plan_cu
    assert "gpu.regions.size() != 19" in plan_cu
    p_scan = plan_cu.index('add_region("scan_runtime_cache"')
    p_bapi = plan_cu.index('add_region("batch_api_cache"')
    p_gram = plan_cu.index('add_region("gram"')
    assert p_scan < p_bapi < p_gram, "19 region 顺序错误（batch_api_cache 位置）"
    assert "batch_api_cache_for_device0" in plan_cu
    assert "batch_api_max_events" in plan_cu
    # offset cache 项必须移出 n_theta>0 分支（始终计入）：在 ampcalc_cache_for_gpu
    # 函数体内 offset 项先于 if (n_theta > 0) 出现。
    m_amp = re.search(
        r"std::size_t\s+ampcalc_cache_for_gpu\s*\(.*?\n\}\n", plan_cu, flags=re.S
    )
    assert m_amp, "未找到 ampcalc_cache_for_gpu 定义"
    body_amp = m_amp.group(0)
    body_amp = body_amp[body_amp.index("{"):]
    assert "ev_off_size" in body_amp and "amp_off_size" in body_amp
    i_off = body_amp.index("ev_off_size")
    i_theta = body_amp.index("if (n_theta > 0)")
    assert i_off < i_theta, "offset cache 项仍在 if (n_theta>0) 分支内（应始终计入）"
    # env 在计划期一次冻结为 ExecutionPolicy；consumer 不再各自 getenv。
    assert "executionPolicyFromEnv(max_known_sample_events)" in plan_cu
    assert 'p.keep_slamp = env_present("CTPWA_KEEP_SLAMP");' in plan_cu
    assert "withProgramStaticPolicy" not in plan_cu
    assert "withProgramStaticPolicy" not in runtime_cu
    assert "program.earlyStaticSLReleaseEnabled() && !policy.keep_slamp" in plan_cu
    assert "program->earlyStaticSLReleaseEnabled() && !policy.keep_slamp" in runtime_cu
    assert "applyExecutionPolicy(policy)" in runtime_cu, (
        "RuntimeContext 未在 addBlock 前调用 AmpCalc::applyExecutionPolicy(policy)"
    )
    assert "setSlBatchBytes(policy.sl_batch_bytes)" in runtime_cu, (
        "RuntimeContext 未调用 AmpCasDecay::setSlBatchBytes(policy.sl_batch_bytes)"
    )
    # 唯一允许的例外：仅测试用故障注入钩子 CTPWA_TEST_FAIL_RUNTIME_CTX（验证
    # RuntimeContext 构造中途异常时 release guard 回收 AmpCalc 持久缓冲）。它不参与
    # 策略/布局/容量决策；其余任何 getenv 仍禁止（策略应在计划/构造期冻结）。
    runtime_cu_no_test_hook = runtime_cu.replace(
        'std::getenv("CTPWA_TEST_FAIL_RUNTIME_CTX")', ""
    )
    assert "getenv" not in runtime_cu_no_test_hook, (
        "Runtime.cu 不应再 getenv（除仅测试故障注入钩子 CTPWA_TEST_FAIL_RUNTIME_CTX；"
        "策略应在计划/构造期冻结）"
    )
    assert 'std::getenv("CTPWA_TEST_FAIL_RUNTIME_CTX")' in runtime_cu
    assert "scan_ctxs" not in runtime_cu and "scan_context(int" not in runtime_cu, (
        "Runtime.cu 仍按 k 缓存多个 scan context；应改为唯一 scan_ctx"
    )
    assert "scan_context()" in runtime_cu
    assert re.search(r"scan_ctx\s*=\s*std::make_unique<RuntimeContext>", runtime_cu)
    assert re.search(r"batches|batch\.momenta\.size\(\)", runtime_cu)
    # Runtime 消费冻结 policy 与唯一 scan context 的报告接口
    for tok in (
        "fitScanRuntimeCacheBytesPerGpu", "fitScanSlTablePeakBytesPerGpu",
        "fitScanSlAuxPeakBytesPerGpu", "fitScanSlScratchPeakBytesPerGpu",
        "fitScanAmpCalcCacheBytesPerGpu", "fitScanReduceScratchBytesPerGpu",
    ):
        assert tok in runtime_cu, f"Runtime.cu 缺少 {tok} 实现"
    # batch API 上下文懒建；batch API 事件分块；A 物化改走 computeBlockAmplitudes；
    # Runtime 不再直接调用 AmpCasDecay::getAmps。
    for tok in (
        "fitBatchApiCachePeakBytesPerGpu", "ensure_batch_ctx()",
        "effective_batch_api_chunk_cap()", "slice_momenta_batch(",
        "computeBlockAmplitudes(", "blockCas(", "batch_api_cap_events_",
        "batch_api_buf_peak_bytes_",
    ):
        assert tok in runtime_cu, f"Runtime.cu 缺少 {tok} 符号"
    assert "->getAmps(" not in runtime_cu and "cas->getAmps" not in runtime_cu, (
        "Runtime.cu 仍直接调用 AmpCasDecay::getAmps（应改走 computeBlockAmplitudes）"
    )
    m_initf = re.search(
        r"void\s+AmplitudeRuntime::Impl::init_fit_state\s*\(.*?\n\}\n",
        runtime_cu,
        flags=re.S,
    )
    assert m_initf, "未找到 init_fit_state 定义"
    initf_body = m_initf.group(0)
    assert "batch_ctx = std::make_unique<RuntimeContext>" not in initf_body, (
        "fit runtime 的 init_fit_state 不得立即创建 batch_ctx（应懒建 ensure_batch_ctx）"
    )
    assert "fit_ctx = std::make_unique<RuntimeContext>" in initf_body
    # 多卡 reduce scratch 进入计划公式（runtime_cache / nll_workspace / scan）
    assert "n_theta) * kDoubleBytes" in plan_cu
    assert "3 * na * cpx" in plan_cu
    # 不查空闲显存（chunk 策略）：ExecutionPlan.cu 不调用 query/GetInfo
    assert "cudaMemGetInfo" not in plan_cu
    assert "query_device_memory" not in plan_cu
    assert "CTPWA_WR_BATCH" in plan_cu and "CTPWA_TRUTH_BATCH" in plan_cu
    assert "CTPWA_JIT" in plan_cu and "CTPWA_KEEP_SLAMP" in plan_cu


def test_device_manager_b3_query_failure_never_falls_back_to_total_memory():
    """B3：设备查询失败必须显式 FAIL，不得回退 total_memory；capacity 走 plan。"""
    dm_h = code_of(INCLUDE_DIR / "device" / "DeviceManager.cuh")
    dm_cu = code_of(SRC_DIR / "device" / "DeviceManager.cu")
    backend_h = code_of(INCLUDE_DIR / "device" / "Backend.h")
    backend_cpp = code_of(SRC_DIR / "device" / "Backend.cpp")

    assert "free_memory_known" in dm_h and "free_memory_known" in dm_cu
    # 统一查询原语在 Backend；DeviceManager 不再直接 cudaMemGetInfo
    assert re.search(r"query_device_memory\s*\(", backend_h)
    assert re.search(r"query_device_memory\s*\(", backend_cpp)
    assert "cudaMemGetInfo" not in dm_cu, "DeviceManager.cu 仍直接调用 cudaMemGetInfo"
    assert "query_device_memory" in dm_cu
    # peer 原语（供 MultiGpuStorage 迁移）
    assert re.search(r"peer_copy\s*\(", backend_h)
    assert re.search(r"peer_reduce_sum\s*\(", backend_h)
    # 旧回退分支必须彻底消失
    assert not re.search(r"free_memory\s*>\s*0", dm_cu), (
        "DeviceManager.cu 仍有 free_memory>0 ? ... total_memory 回退"
    )
    assert "(free memory query failed)" in dm_cu
    assert "free_memory_known=false" in dm_cu or "free_memory_known = false" in dm_cu
    # 新 plan-based capacity 与纯 host 可测入口
    assert re.search(
        r"checkCapacity\s*\(\s*const\s+ctpwa::FitExecutionPlan\s*&", dm_h
    ), "DeviceManager 缺少 checkCapacity(FitExecutionPlan)"
    assert "evaluate_plan_capacity" in dm_h and "evaluate_plan_capacity" in dm_cu
    assert "plan.per_gpu" in dm_cu or "per_gpu" in dm_cu
    # skip 语义字段与 helper（只有已知容量不足才允许 CTPWA_SKIP_MEM_CHECK）。
    for tok in ("capacity_known", "skip_allowed", "capacity_skip_allowed"):
        assert tok in dm_h, f"DeviceManager.cuh 缺少 {tok}"
        assert tok in dm_cu, f"DeviceManager.cu 缺少 {tok}"
    assert "skip_allowed = (result.overall == DeviceManager::CapacityStatus::FAIL)" in dm_cu
    assert "any_unknown" in dm_cu
    # MemoryLayout 依赖已移除（头文件删除后仍可编译）
    assert "MemoryLayout.h" not in dm_h
    assert "MemoryLayout.h" not in code_of(SRC_DIR / "device" / "DeviceManager.cu")


def test_runtime_spec_fit_plan_wiring_and_reports():
    """RuntimeSpec mode/streaming、makeFitRuntime(plan)、fit 报告与 Python 绑定接线。"""
    plan_h = code_of(INCLUDE_DIR / "runtime" / "ExecutionPlan.h")
    rt_h = code_of(INCLUDE_DIR / "runtime" / "Runtime.h")
    rt_cu = code_of(SRC_DIR / "runtime" / "Runtime.cu")
    main_cu = code_of(SRC_DIR / "app" / "main.cu")

    # batch_mode 字段已迁移为 mode/streaming/event_layout
    assert "batch_mode" not in plan_h
    assert "batch_mode" not in rt_cu
    assert re.search(r"RuntimeMode\s+mode\s*=", plan_h)
    assert re.search(r"bool\s+streaming\s*=\s*false", plan_h)
    assert re.search(
        r"std::optional\s*<\s*RuntimeEventLayout\s*>\s+event_layout", plan_h
    )
    assert "RuntimeEventLayout" in plan_h
    # Runtime 消费计划：makeFitRuntime(plan)/fitPlan/报告接口
    assert re.search(
        r"makeFitRuntime\s*\(\s*const\s+FitExecutionPlan\s*&", rt_h
    ), "RuntimeBuilder 缺少 makeFitRuntime(const FitExecutionPlan&)"
    for tok in (
        "hasFitPlan()", "fitPlan()", "fitSlTablePeakBytesPerGpu()",
        "fitSlScratchPeakBytesPerGpu()", "fitCasAuxPeakBytesPerGpu()",
        "fitAmpCalcCacheBytesPerGpu()", "fitRuntimeCacheBytesPerGpu()",
        # 唯一 scan context 报告
        "fitScanRuntimeCacheBytesPerGpu()", "fitScanSlTablePeakBytesPerGpu()",
        "fitScanSlAuxPeakBytesPerGpu()", "fitScanSlScratchPeakBytesPerGpu()",
        "fitScanAmpCalcCacheBytesPerGpu()", "fitScanReduceScratchBytesPerGpu()",
        # batch API 上下文（懒建；仅 device0）报告
        "fitBatchApiCachePeakBytesPerGpu()",
    ):
        assert tok in rt_h, f"Runtime.h 缺少 {tok}"
    # 旧 resolve_fit_runtime_spec 已合并进 ExecutionPlan；runtime 调 resolveRuntimeSpec
    assert "resolveRuntimeSpec" in rt_cu
    assert "resolve_fit_runtime_spec" not in rt_cu
    # runtime 不另算 Fit 计划/workspace 公式（buildFitExecutionPlan 由调用方/计划层）
    assert "buildFitExecutionPlan" not in rt_cu
    assert "AmpCalc" not in plan_h and "AmpProgram.h" not in plan_h
    # Python 绑定：RuntimeSpec mode/streaming/hasEventLayout/batchMode + fit 报告 + analysis 诊断
    for tok in (
        'pybind11::arg("mode") = "batch"',
        'pybind11::arg("streaming") = false',
        '"hasEventLayout"', '"batchMode"',
        "fitRuntimeCacheBytesPerGpu", "fitSlTablePeakBytesPerGpu",
        "fitAmpCalcCacheBytesPerGpu", "fitCasAuxPeakBytesPerGpu",
        "fitSlScratchPeakBytesPerGpu",
        "fitScanRuntimeCacheBytesPerGpu", "fitScanSlTablePeakBytesPerGpu",
        "fitScanSlAuxPeakBytesPerGpu", "fitScanSlScratchPeakBytesPerGpu",
        "fitScanAmpCalcCacheBytesPerGpu", "fitScanReduceScratchBytesPerGpu",
        "fitBatchApiCachePeakBytesPerGpu",
        "batchApiMaxEvents", "batchApiAmpcalcCacheBytes",
        "batchApiSlPeakBytes", "batchApiSlAuxBytes", "batchApiSlScratchBytes",
        "batchApiABytes", "batchApiWorkspaceBytes", "batchApiOutputBytes",
        "batchApiCacheBytes",
        "checkCapacityDetailed", "capacityKnown", "skipAllowed",
        '"_fit_plan"', '"_memory_ledger"',
        "deviceFreeMemoryKnown",
    ):
        assert tok in main_cu, f"main.cu 缺少绑定 {tok}"


# ---------------------------------------------------------------------------
# 3) 模型层 / ResultBuilder / PhspGramBuild：不反向依赖 runtime 上层
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rel", _MODEL_FILES)
def test_model_layer_does_not_depend_on_runtime_or_analysis(rel):
    path = REPO_ROOT / rel
    assert path.exists(), f"缺少 {rel}"
    incs = includes(path)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad_direct = [
        i for i in incs
        if norm_include(i).startswith("runtime/")
        or Path(norm_include(i)).name in {"Runtime.h", "AmpProgram.h", "ExecutionPlan.h", "Analysis.h"}
        or norm_include(i).startswith("app/")
        or norm_include(i).startswith("analysis/")
    ]
    assert not bad_direct, f"{rel} 模型层不得依赖 runtime/analysis/app: {bad_direct}"
    for target in _MODEL_FORBIDDEN_TARGETS:
        chain = transitive_reaches(rel, target)
        assert chain is None, f"{rel} 传递依赖到 {target}: {' -> '.join(chain or [])}"
    code = code_of(path)
    hits = [pat for pat in _MODEL_FORBIDDEN_TEXT if re.search(pat, code)]
    assert not hits, f"{rel} 模型层出现 runtime 符号: {hits}"


@pytest.mark.parametrize("rel", _HELPER_FILES)
def test_result_builder_and_phsp_gram_build_do_not_depend_on_runtime(rel):
    path = REPO_ROOT / rel
    assert path.exists(), f"缺少 {rel}"
    incs = includes(path)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad_direct = [
        i for i in incs
        if norm_include(i).startswith("runtime/")
        or Path(norm_include(i)).name in {"Runtime.h", "AmpProgram.h", "ExecutionPlan.h"}
    ]
    assert not bad_direct, f"{rel} 不得直接依赖 runtime: {bad_direct}"
    for target in _HELPER_FORBIDDEN_TARGETS:
        chain = transitive_reaches(rel, target)
        assert chain is None, f"{rel} 传递依赖到 {target}: {' -> '.join(chain or [])}"
    code = code_of(path)
    hits = [pat for pat in _MODEL_FORBIDDEN_TEXT if re.search(pat, code)]
    assert not hits, f"{rel} 出现 runtime 符号（应通过 FitSnapshot/host FitResult 协作）: {hits}"


# ---------------------------------------------------------------------------
# 4) owning / move-only / workspace 不进公共头；AmpProgram host-only
# ---------------------------------------------------------------------------

def test_runtime_headers_do_not_expose_device_or_workspace_handles():
    runtime_h = code_of(INCLUDE_DIR / "runtime" / "Runtime.h")
    plan_h = code_of(INCLUDE_DIR / "runtime" / "ExecutionPlan.h")
    program_h = code_of(INCLUDE_DIR / "runtime" / "AmpProgram.h")

    # 设备/缓冲句柄与 workspace 数据指针的语义黑名单（允许计划元数据
    # is_cuda / workspace_bytes* / amp_bytes* —— 它们是预算与策略字段）。
    handle_patterns = (
        r"\bcudaMalloc\b", r"\bcudaFree\b", r"\bcudaMemcpy\b", r"\bcudaSetDevice\b",
        r"\bcudaDeviceSynchronize\b", r"\bcudaStream\w*", r"\bcuda_runtime\b",
        r"\b__global__\b", r"\bDevBuffer\b", r"\bMultiGpuStorage\b",
        r"\bDeviceGuard\b", r"\bd_all_amplitudes\b", r"\bworkspace_data\b",
        r"\bworkspace_ptr\b", r"\bworkspace_handle\b", r"\bvoid\s*\*",
    )

    # AmpProgram：纯 host 不可变程序；不得出现设备缓冲/求值器/workspace 状态。
    assert re.search(r"\bclass\s+AmpProgram\b", program_h)
    assert re.search(r"static\s+std::shared_ptr\s*<\s*const\s+AmpProgram\s*>\s+build\s*\(", program_h)
    for bad_pat in handle_patterns + (r"\bAmpCalc\b", r"\bworkspace"):
        assert not re.search(bad_pat, program_h), (
            f"AmpProgram.h 不应出现设备/可变状态句柄（模式 {bad_pat}）"
        )
    assert re.search(r"std::shared_ptr\s*<\s*const\s+AmpProgram\s*>\s+program_", runtime_h), (
        "RuntimeBuilder 应只持有一份不可变 shared_ptr<const AmpProgram>"
    )

    # ExecutionPlan：只描述策略与字节/偏移预算，不持有设备/workspace 指针。
    # 注意：ResolvedRuntimeSpec::is_cuda 与 BatchExecutionPlan::workspace_* /
    # workspace_layouts_per_gpu 是合法的策略/账本/布局元数据字段，不是设备句柄；
    # 只禁止 API 调用/设备类型/裸指针。
    for field in ("amp_table_bytes", "intensity_bytes", "workspace_bytes",
                  "workspace_bytes_per_gpu", "workspace_layouts_per_gpu",
                  "events_offsets", "amp_offsets", "events_per_gpu"):
        assert field in plan_h, f"BatchExecutionPlan 缺少字段 {field}"
    for bad_pat in handle_patterns + (r"\bAmpCalc\b",):
        assert not re.search(bad_pat, plan_h), (
            f"ExecutionPlan.h 不应出现设备/求值器状态句柄（模式 {bad_pat}）"
        )
    # 冻结合同：ExecutionPlan.h 只含策略/计划结构声明与该层公开函数声明，
    # 不含 AmpProgram/AmpCalc/EventLayout 等其它类型，也不含函数实现。
    declared = set(re.findall(
        r"\b(?:struct|class|enum\s+class)\s+([A-Za-z_]\w*)", plan_h
    ))
    assert declared <= {
        "RuntimeBackend", "RuntimePrecision", "RuntimeSpec",
        "ResolvedRuntimeSpec", "WorkspaceLayout", "BatchExecutionPlan",
        # Fit/Resident 计划层类型（允许面；纯 host 元数据，不含设备/求值器句柄）
        "RuntimeMode", "RuntimeEventLayout", "RegionBudget", "GpuMemoryPlan",
        "FitExecutionPlan",
        # buildFitExecutionPlan 参数类型（仅前向声明；本头不 include AmpProgram.h）
        "AmpProgram",
    }, f"ExecutionPlan.h 出现计划层之外的公共类型: {sorted(declared)}"
    assert not re.search(r"\)\s*(?:const\s*)?\{", plan_h), (
        "ExecutionPlan.h 应只声明接口，不应包含函数实现"
    )

    # AmpEvaluator：opaque Impl + unique_ptr 独占 runtime；无 shared_ptr/workspace 访问器。
    m_eval = re.search(r"class\s+AmpEvaluator\s*\{(.*?)\n\};", runtime_h, flags=re.S)
    assert m_eval, "Runtime.h 中找不到 class AmpEvaluator 定义"
    eval_block = m_eval.group(1)
    assert re.search(r"\bstruct\s+Impl\s*;", eval_block)
    assert re.search(r"std::unique_ptr\s*<\s*Impl\s*>\s+impl_\s*;", eval_block)
    assert re.search(r"AmpEvaluator\s*\(\s*const\s+AmpEvaluator\s*&\s*\)\s*=\s*delete", eval_block)
    assert re.search(r"AmpEvaluator\s*\(\s*AmpEvaluator\s*&&\s*\)", eval_block)
    assert "shared_ptr" not in eval_block, "AmpEvaluator 不得通过 shared_ptr 共享 runtime"
    assert not re.search(r"\b(workspace|ampCalc|getRuntime)\s*\(", eval_block), (
        "AmpEvaluator 公共/私有接口不得暴露 workspace/ampCalc/runtime 访问器（只读 program 查询允许）"
    )
    assert re.search(r"std::vector\s*<\s*double\s*>\s+intensity\s*\(", eval_block), (
        "AmpEvaluator 应暴露 CPU double intensity 窄接口"
    )

    # AmplitudeRuntime：不可 copy/move；workspace 不暴露为公共访问器
    # （C++ 内部的 ampCalc() 拟合访问器允许存在，但不进入 Python 公共窄接口）。
    m_rt = re.search(r"class\s+AmplitudeRuntime\s*\{(.*?)\n\};", runtime_h, flags=re.S)
    assert m_rt, "Runtime.h 中找不到 class AmplitudeRuntime 定义"
    rt_block = m_rt.group(1)
    assert re.search(r"AmplitudeRuntime\s*\(\s*const\s+AmplitudeRuntime\s*&\s*\)\s*=\s*delete", rt_block)
    assert re.search(r"AmplitudeRuntime\s*\(\s*AmplitudeRuntime\s*&&\s*\)\s*=\s*delete", rt_block)
    assert re.search(r"std::unique_ptr\s*<\s*Impl\s*>\s+impl_\s*;", rt_block)
    assert not re.search(r"\bworkspace\b", rt_block), "Runtime.h 不得暴露 workspace 成员/接口"
    for required in ("intensity", "evaluateAmplitudes", "amplitudeDerivatives", "lastPlan"):
        assert required in rt_block, f"AmplitudeRuntime 缺少接口 {required}"

    # 整个 runtime 头/实现中不得出现 shared_ptr<AmplitudeRuntime> 或 shared_ptr<AmpEvaluator>。
    for rel in _runtime_all_files():
        code = code_of(REPO_ROOT / rel)
        assert not re.search(
            r"shared_ptr\s*<\s*(?:const\s+)?AmplitudeRuntime\s*>", code
        ), f"{rel} 出现 shared_ptr<AmplitudeRuntime>（违反 owning 契约）"
        assert not re.search(
            r"shared_ptr\s*<\s*(?:const\s+)?AmpEvaluator\s*>", code
        ), f"{rel} 出现 shared_ptr<AmpEvaluator>"


def test_runtime_headers_and_sources_have_no_singleton_or_global_registry():
    runtime_h = code_of(INCLUDE_DIR / "runtime" / "Runtime.h")
    m_builder = re.search(r"class\s+RuntimeBuilder\s*\{(.*?)\n\};", runtime_h, flags=re.S)
    assert m_builder, "Runtime.h 中找不到 class RuntimeBuilder 定义"
    builder_block = m_builder.group(1)
    # 构造器公开、成员只应有不可变 program_；无单例访问器/静态实例。
    assert re.search(r"std::shared_ptr\s*<\s*const\s+AmpProgram\s*>\s+program_\s*;", builder_block)
    for bad in (r"\binstance\s*\(", r"\bgetInstance\b", r"\bsingleton\b",
                r"\bglobal\b", r"\bstatic\s+RuntimeBuilder\b"):
        assert not re.search(bad, builder_block, flags=re.I), (
            f"RuntimeBuilder 不应有单例/全局入口: {bad}"
        )

    for rel in _runtime_all_files():
        code = code_of(REPO_ROOT / rel)
        assert not re.search(r"\bgetInstance\b|\bsingleton\b", code, flags=re.I), (
            f"{rel} 出现单例入口"
        )
        # 函数级/文件级 static 缓存不得缓存可变 runtime/evaluator/program 实例。
        assert not re.search(
            r"\bstatic\s+(?:std::)?(?:unique_ptr|shared_ptr)\s*<\s*(?:const\s+)?"
            r"(?:AmplitudeRuntime|AmpEvaluator)\b", code
        ), f"{rel} 出现 static 缓存 mutable runtime/evaluator"
        assert not re.search(
            r"\bstatic\s+(?:std::)?(?:map|unordered_map|vector)\s*<[^;>]*"
            r"(?:Runtime|AmpProgram|AmpEvaluator)[^;>]*>", code
        ), f"{rel} 出现全局/静态 runtime/program 注册表"


# ---------------------------------------------------------------------------
# 5) INV：运行期消费预计算 SL 组合/置换拓扑（AmpProgram -> AmpCasDecay）
# ---------------------------------------------------------------------------

def test_runtime_consumes_precomputed_sl_and_perm_topology():
    """AmpCasDecay 不再在 computeSLAmps/prepareModelIndices 重算 SL/置换拓扑。

    * AmpProgramChain 保存 sl_combinations + 预计算置换拓扑（build 期一次）；
    * RuntimeContext 在 prepareModelIndices 前透传给 AmpCasDecay；
    * AmpCasDecay::getSLCombinations 优先预计算（校验步数），未设置时回退旧
      host-only slCombinations；置换拓扑同理优先消费预计算，索引空间/全同组
      不一致时回退 buildPermTopology（fallback 保留）。
    """
    prog_h = code_of(INCLUDE_DIR / "runtime" / "AmpProgram.h")
    for field in ("sl_combinations", "perm_index_space", "perm_maps", "perm_signs"):
        assert field in prog_h, f"AmpProgramChain 缺少预计算字段 {field!r}"

    amp = code_of(SRC_DIR / "runtime" / "AmpProgram.cu")
    for needle in (
        "sl_combinations_per_jp",
        "precomputeChainPermTopology",
        "buildPermTopology",
        "chain_prog.sl_combinations",
        "chain_prog.perm_index_space",
        "chain_prog.perm_maps",
        "chain_prog.perm_signs",
    ):
        assert needle in amp, f"AmpProgram.cu 未透传预计算数据 {needle!r}"

    rt = code_of(SRC_DIR / "runtime" / "Runtime.cu")
    assert "cas->setSLCombinations(chain.sl_combinations)" in rt, (
        "RuntimeContext 未把 AmpProgramChain::sl_combinations 透传给 AmpCasDecay"
    )
    assert "cas->setPermTopology(chain.perm_index_space, chain.perm_maps" in rt, (
        "RuntimeContext 未把预计算置换拓扑透传给 AmpCasDecay"
    )
    assert rt.index("cas->setSLCombinations(chain.sl_combinations)") < \
        rt.index("cas->prepareModelIndices(final_order)"), (
            "setSLCombinations 必须在 prepareModelIndices 之前调用"
        )
    assert rt.index("cas->setPermTopology(chain.perm_index_space") < \
        rt.index("cas->prepareModelIndices(final_order)"), (
            "setPermTopology 必须在 prepareModelIndices 之前调用"
        )

    ampgen_h = code_of(INCLUDE_DIR / "amplitude" / "AmpGen.cuh")
    for sym in (
        "setSLCombinations(",
        "setPermTopology(",
        "applyPrecomputedPermTopology(",
        "precomputed_sl_combinations_",
        "precomputed_perm_index_space_",
    ):
        assert sym in ampgen_h, f"AmpGen.cuh 缺少预计算接口/成员 {sym!r}"

    ampgen = code_of(SRC_DIR / "amplitude" / "AmpGen.cu")
    for sym in (
        "AmpCasDecay::setSLCombinations",
        "AmpCasDecay::setPermTopology",
        "AmpCasDecay::applyPrecomputedPermTopology",
        "AmpCasDecay::buildPermTopologies",
        "::slCombinations(desc_.nodes())",  # 未预计算 fallback 保留
    ):
        assert sym in ampgen, f"AmpGen.cu 缺少 {sym!r}"

    m = re.search(
        r"void\s+AmpCasDecay::computeSLAmpsImpl\s*\(.*?\n\{(.*?)\n\}\n",
        ampgen,
        flags=re.S,
    )
    assert m, "未找到 AmpCasDecay::computeSLAmpsImpl 定义"
    body = m.group(1)
    assert "getSLCombinations()" in body, "computeSLAmps 未消费（预计算优先的）SL 组合"
    assert "slCombinations(desc_.nodes())" not in body, (
        "computeSLAmps 仍在直接做 SL 笛卡尔积"
    )
    assert "buildPermTopology(" not in body, (
        "computeSLAmps 仍直接调用 buildPermTopology 重算置换拓扑"
    )
    assert "applyPrecomputedPermTopology()" in body, (
        "computeSLAmps 缺少预计算置换拓扑消费"
    )
    assert ampgen.count("if (!applyPrecomputedPermTopology()) buildPermTopologies();") >= 2, (
        "prepareModelIndices/computeSLAmps 应优先消费预计算、仅在不可用时回退"
    )
