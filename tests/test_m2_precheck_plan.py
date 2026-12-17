"""M1 底座修复③：显存预检消费 ParameterPlan 的接线/文档契约（静态+纯 host 单测入口）。

背景（task-18 / session-69ecb 核验）：
`FitAllocationAdapter::buildMemoryLayout` 原先按原始 config 的 `Resonances.free`
判定 early static SL 保留量——保守但未消费 ParameterPlan 中的 fix_var/free_var/
trans/var_equal 结算结果。修复后：
  * `buildMemoryLayout` 接收 `const ctpwa::ParameterPlan&`，由 `Initialize.cu`
    传入 fit runtime 的 `program().parameterPlan()`（与实际拟合计划同源）；
  * `planCasKeep` 从 `plan.blocks` / `plan.theta`（slots、var_equal_ghosts、
    conjugate_broadcasts、`ResonanceBinding.free_params`）判定每个 chain×JP 是否
    保留，并校验 `plan.blocks` 与 chain×JP 映射一致（不一致显式抛
    `std::runtime_error`，绝不静默低估）；
  * MemoryLayout 尺寸公式保持不变；`early_sl_release=false`（trans/var_equal 或
    CTPWA_KEEP_SLAMP）仍按全表累计；PHASE 2B TEMPORARY 标记与 2C 删除条件保留。

行为验收由纯 host C++ 单测 `tests/cpu_backend/test_precheck_plan.cpp` 覆盖
（无 fix_var 与旧规则一致、fix_var 全固定按 plan 减少、free_var/部分固定不低估、
映射错误 fail-fast、trans/var_equal 不变、example R_Keta 链保留）。本文件只做
静态接线与“构建脚本已接入”的契约检查，不初始化 analysis、不需要 GPU/数据文件。
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ADAPTER = REPO / "include" / "app" / "FitAllocationAdapter.h"
INITIALIZE = REPO / "src" / "app" / "Initialize.cu"
CPU_TEST = REPO / "tests" / "cpu_backend" / "test_precheck_plan.cpp"
BUILD_SH = REPO / "tests" / "cpu_backend" / "build_and_run.sh"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _squash(text: str) -> str:
    """压平空白，便于对 C++ 签名/调用做不敏感换行的匹配。"""
    return re.sub(r"\s+", " ", text)


def test_build_memory_layout_consumes_parameter_plan():
    """buildMemoryLayout/planCasKeep 必须从 ParameterPlan 取 keep 依据，不再读 config_res。"""
    raw = _read(ADAPTER)
    code = _squash(raw)

    assert re.search(
        r"static\s+(?:ctpwa::)?MemoryLayout\s+buildMemoryLayout\s*\(", code
    ), "buildMemoryLayout 缺失"
    # 参数表：geometry, chains_info, plan, events, ...
    sig = code[code.index("buildMemoryLayout("):]
    sig = sig[: sig.index(")")]
    assert "const ctpwa::ParameterPlan& plan" in sig, (
        f"buildMemoryLayout 必须消费 const ctpwa::ParameterPlan&；实际签名: {sig}"
    )
    assert "ResonanceConfig" not in code, (
        "buildMemoryLayout 不应再依赖原始 config_res/ResonanceConfig"
    )
    assert "config_res" not in code, "FitAllocationAdapter 不应再出现 config_res"
    assert "getResonances" not in code, "预检不应再读 ConfigParser::getResonances()"

    # keep 规则必须来自 plan.blocks/theta 的这些字段（保守 superset）。
    assert re.search(r"static\s+std::vector<bool>\s+planCasKeep\s*\(", code), (
        "planCasKeep helper 缺失"
    )
    for needle in (
        "plan.blocks",
        ".free_params",
        "plan.theta.slots",
        "plan.theta.var_equal_ghosts",
        "plan.theta.conjugate_broadcasts",
    ):
        assert needle in code, f"planCasKeep 未消费计划字段 {needle!r}（可能低估保留量）"

    # 映射不一致必须显式抛错，不得静默低估。
    assert re.search(
        r"throw\s+std::runtime_error\s*\([^;]*(?:映射不一致|不一致|mismatch)",
        code,
    ), "planCasKeep/buildMemoryLayout 缺少 plan 与 chain×JP 映射不一致的 fail-fast"
    assert "planCasKeep(chains_info, plan)" in code


def test_precheck_formula_unchanged_and_temporary_marker_kept():
    """不新增尺寸公式：sl_peak_count 公式保持原样；PHASE 2B TEMPORARY 标记仍在。"""
    raw = _read(ADAPTER)
    code = _squash(raw)

    # PHASE 2B TEMPORARY + Phase 2C 删除条件（test_m2_boundaries 也检查，这里防回退）。
    assert re.search(r"PHASE\s*2B\s+TEMPORARY", raw, re.I)
    assert re.search(r"Phase\s*2C", raw, re.I)
    assert re.search(r"删除|移除|remove|delete", raw, re.I)

    # 既有峰值公式不动：peak = max(peak, retained + current rows)；keep 才累加 retained。
    assert re.search(
        r"n_slcombs_total\s*=\s*std::max\(\s*n_slcombs_total\s*,\s*"
        r"n_slcombs_retained\s*\+\s*n_sl_rows\s*\)",
        code,
    ), "sl_peak_count 的既有峰值公式被改动"
    assert re.search(r"if\s*\(\s*keep_cas\s*\)\s*n_slcombs_retained\s*\+=\s*n_sl_rows", code)
    assert re.search(r"layout\.sl_peak_count\s*=\s*n_slcombs_total\s*;", code)
    # early=false 路径仍全表累计（trans/var_equal/CTPWA_KEEP_SLAMP 语义不变）。
    assert re.search(
        r"if\s*\(\s*!early_sl_release\s*\)\s*\{\s*n_slcombs_total\s*\+=\s*n_sl_rows\s*;\s*continue\s*;\s*\}",
        code,
    ), "early_sl_release=false 的全表累计路径被改动"
    # keep 只在 early 模式由 plan 派生。
    assert re.search(
        r"if\s*\(\s*early_sl_release\s*\)\s*cas_keep\s*=\s*planCasKeep\(chains_info,\s*plan\)\s*;",
        code,
    )


def test_initialize_passes_runtime_plan_not_config_res():
    """Initialize.cu 把 runtime_->program().parameterPlan() 传给 buildMemoryLayout。"""
    raw = _read(INITIALIZE)
    code = _squash(raw)

    assert re.search(
        r"const\s+auto&\s+fit_plan\s*=\s*runtime_->program\(\)\.parameterPlan\(\)\s*;",
        code,
    ), "Initialize.cu 应把 fit runtime 的 ParameterPlan 传给内存预检"
    # fit_plan 必须实际传入 buildMemoryLayout 调用。
    call_start = code.index("FitAllocationAdapter::buildMemoryLayout(")
    call = code[call_start: call_start + 600]
    assert "geometry, chains_info_, fit_plan, events" in call, (
        f"buildMemoryLayout 调用未传 fit_plan: {call}"
    )
    # 不再按 config_res 判定保留量。
    assert "const auto& config_res" not in code
    assert not re.search(r"buildMemoryLayout\([^;]*getResonances", code), (
        "Initialize.cu 仍把 config 的 Resonances 传给 buildMemoryLayout"
    )


def test_precheck_host_unit_covers_plan_keep_contract():
    """纯 host C++ 单测存在并覆盖：旧规则一致、fix_var 减少、fail-fast、example。"""
    text = _read(CPU_TEST)
    for needle in (
        "FitAllocationAdapter.h",
        "planCasKeep",
        "buildMemoryLayout",
        "fix_var",
        "free_var",
        "std::runtime_error",
        "example",
        "sl_peak_count",
        "MemoryLayout",
    ):
        assert needle in text, f"test_precheck_plan.cpp 缺少覆盖点 {needle!r}"
    # 至少覆盖：无 fix_var 匹配旧规则、fix_var 全固定释放、部分固定不低估、映射 fail-fast。
    for label in ("[1]", "[2]", "[3]", "[4]", "[5]"):
        assert label in text, f"test_precheck_plan.cpp 缺少测试段 {label}"


def test_precheck_host_unit_wired_into_cpu_backend_script():
    """build_and_run.sh 应构建并运行 test_precheck_plan（与其它 host 单测同一门禁）。"""
    sh = _read(BUILD_SH)
    assert "test_precheck_plan" in sh, (
        "tests/cpu_backend/build_and_run.sh 未接入 test_precheck_plan.cpp；"
        "该文件由 host-model 写域维护，需加入 build+run target（编译命令见测试文件头）"
    )
    assert "test_precheck_plan.cpp" in sh
    assert re.search(r"-o\s+\"?\$\{OUT\}/test_precheck_plan", sh)
    assert re.search(r"\"?\$\{OUT\}/test_precheck_plan\"?", sh)
