#!/usr/bin/env bash
# 设备内存分配出口检查（阶段 4.2 的机械门禁）
#
# 规则：`cudaMalloc` / `cudaFree` 只允许出现在**所有权原语**与后端层，
# 业务代码要"缓冲"而不是"内存"（用 DevBuffer / 各 workspace 的成员）。
#
# 允许清单：
#   include/device/DevBuffer.h     所有权原语本身
#   include/device/Backend.h       ctpwa::alloc / dealloc 两个薄封装
#   src/device/Backend.cpp         后端实现
#   src/device/DeviceManager.cu    设备模块
#   include/cpu_shims/             CPU 后端的假实现
#
# 用法:
#   bash scripts/check_alloc_calls.sh            # 棘轮：违规**分配**数 > 预算 → exit 1
#   bash scripts/check_alloc_calls.sh --stats    # 只打印计数（跟踪进度）
#
# 预算只统计 `cudaMalloc`（分配），不统计 `cudaFree`——理由：
# 多写一个 free 永远是改进（修泄漏），把它算进"只许降"的预算里会**惩罚修 bug**。
# 2026-12 就撞上过：集群上的泄漏修复新增了两个 cudaFree，把预算从 350 顶到 352。
# 现在 free 只做展示，不进预算。
#
# 为什么是棘轮而不是"必须为 0"：这些是**基础原语**，不需要清零；要治的是
# "业务代码直接管内存"。预算写在 scripts/alloc_call_budget.txt，收敛一处就调小一处——
# 新代码不会再加，老代码在改动时顺带收敛。
set -uo pipefail
cd "$(dirname "$0")/.."

STATS_ONLY=false
[[ "${1:-}" == "--stats" ]] && STATS_ONLY=true
BUDGET_FILE="$(dirname "$0")/alloc_call_budget.txt"

ALLOW_FILES=(
    "include/device/DevBuffer.h"
    "include/device/Backend.h"
    "src/device/Backend.cpp"
    "src/device/DeviceManager.cu"
    "include/device/BackendHelpers.h"   # ctpwaCheckedMalloc：带 OOM 诊断的分配包装
    "src/device/AllocLedger.cu"        # 分配台账：记账转发的实现
    "include/device/AllocWrap.h"       # 分配台账：编译期改名入口（#define + 声明）
)
ALLOW_PREFIX=(
    "include/cpu_shims/"
)

is_allowed() {
    local f="$1"
    for p in "${ALLOW_PREFIX[@]}"; do [[ "$f" == "$p"* ]] && return 0; done
    for a in "${ALLOW_FILES[@]}"; do [[ "$f" == "$a" ]] && return 0; done
    return 1
}

# 收集裸调用（跳过整行注释与行尾注释里的提及）
mapfile -t HITS < <(
    grep -rn --include='*.cu' --include='*.cpp' --include='*.cc' \
        --include='*.cuh' --include='*.h' -E "cudaMalloc|cudaFree" src include 2>/dev/null \
        | awk -F: '
            {
                file=$1; line=$2; rest=$0
                sub(/^[^:]*:[^:]*:/, "", rest)
                gsub(/^[ \t]+/, "", rest)
                if (rest ~ /^\/\// || rest ~ /^\*/) next
                # 行内 `cudaMalloc` 只出现在注释里（如 "// 带诊断的 cudaMalloc"）也跳过
                code=rest
                sub(/\/\/.*/, "", code)
                if (code !~ /cudaMalloc|cudaFree/) next
                print file ":" line ":" rest
            }'
)

total=0
viol=0          # 违规总数（分配 + 释放，仅用于展示）
viol_alloc=0    # 违规**分配**数 —— 棘轮预算只认这个
viol_free=0
declare -A per_file=()
for h in "${HITS[@]:-}"; do
    [[ -z "$h" ]] && continue
    f="${h%%:*}"
    total=$((total + 1))
    per_file["$f"]=$(( ${per_file["$f"]:-0} + 1 ))
    if ! is_allowed "$f"; then
        viol=$((viol + 1))
        if [[ "$h" == *cudaMalloc* ]]; then viol_alloc=$((viol_alloc + 1));
        else viol_free=$((viol_free + 1)); fi
        $STATS_ONLY || echo "  违规 $h"
    fi
done

echo "------------------------------------------------------------"
echo "裸 cudaMalloc/cudaFree 总数: $total（允许清单内 $((total - viol))，违规 $viol）"
echo "其中：分配 $viol_alloc 处（进预算）、释放 $viol_free 处（不进预算）"
for f in "${!per_file[@]}"; do
    mark=""
    is_allowed "$f" || mark="  ← 违规"
    printf '  %-38s %3d%s\n' "$f" "${per_file[$f]}" "$mark"
done | sort -k2 -rn
echo "------------------------------------------------------------"

$STATS_ONLY && exit 0

budget=0
# 只取第一行"纯数字"作为预算（允许文件里有注释行，注释里的数字不能混进来）
[[ -f "$BUDGET_FILE" ]] && budget=$(grep -oE '^[0-9]+$' "$BUDGET_FILE" | head -1)
budget=${budget:-0}
echo "棘轮预算: $budget 处裸分配（$BUDGET_FILE）"
if (( viol_alloc > budget )); then
    echo "失败: 违规分配 $viol_alloc > 预算 $budget —— 新增了裸 cudaMalloc。"
    echo "      请改用 DevBuffer / workspace 的成员（见 doc/multigpu-analysis-refactor-plan.md §5.3）。"
    exit 1
fi
echo "通过: 未超过预算。"
