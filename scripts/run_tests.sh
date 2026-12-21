#!/usr/bin/env bash
# ctpwa 测试门禁（发布前必须通过）。
#
#   bash scripts/run_tests.sh                    # 编译 + 全量测试（pytest tests）
#   bash scripts/run_tests.sh --no-build         # 跳过编译，只跑测试
#   bash scripts/run_tests.sh --profile debug-core   # debug 核心冒烟（<=60s，CPU）
#   bash scripts/run_tests.sh --profile debug-extended
#   bash scripts/run_tests.sh --profile functional   # functional CPU（不含 slow）
#   bash scripts/run_tests.sh --profile scenarios    # scenarios CPU（不含 slow）
#   bash scripts/run_tests.sh --profile contracts    # 静态/架构合同
#   bash scripts/run_tests.sh --profile functional-cuda  # 需 CUDA 构建+真卡
#   bash scripts/run_tests.sh --profile scenarios-cuda
#   bash scripts/run_tests.sh --profile perf
#   bash scripts/run_tests.sh --profile hardware     # hardware/ 专项（按 marker 自动 skip）
#   bash scripts/run_tests.sh -k "flatte"        # 其余参数透传 pytest
#
# 多卡常规门禁用 scripts/run_tests_multigpu.sh；原生 float 构建回归用
# scripts/run_tests_float.sh；并行逐文件入口用 scripts/run_tests_parallel.sh。
#
# 后端选择统一用排除法：后端通用测试不标 cpu_only/cuda_required；
# CPU 用 not cuda_required/...，CUDA 用 not cpu_only/...（不用 -m gpu 正选）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD=true
PROFILE="full"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-build) BUILD=false; shift ;;
        --profile) PROFILE="${2:?--profile 需要参数}"; shift 2 ;;
        --profile=*) PROFILE="${1#*=}"; shift ;;
        -h|--help)
            sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
CPU_EXCL='not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data'
CUDA_EXCL='not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data'

TARGETS=()
M_EXPR=""
PROFILE_DEVICE=""

case "$PROFILE" in
    full)
        TARGETS=(tests)
        ;;
    contracts)
        TARGETS=(tests/contracts)
        # C++ host 编译合同标 slow（首次编译可达数分钟）；合同 PR 门禁默认跑快速子集，
        # 完整 `pytest tests/contracts` 或显式 `-m slow` 覆盖编译目标。
        M_EXPR="not slow"
        ;;
    debug-core)
        TARGETS=(tests/debug)
        M_EXPR="debug_core and $CPU_EXCL"
        PROFILE_DEVICE=cpu
        ;;
    debug-extended)
        TARGETS=(tests/debug)
        M_EXPR="$CPU_EXCL"
        PROFILE_DEVICE=cpu
        ;;
    debug-cuda)
        TARGETS=(tests/debug)
        M_EXPR="$CUDA_EXCL"
        PROFILE_DEVICE=cuda
        ;;
    functional)
        TARGETS=(tests/functional)
        M_EXPR="$CPU_EXCL and not slow"
        PROFILE_DEVICE=cpu
        ;;
    functional-cuda)
        TARGETS=(tests/functional)
        M_EXPR="$CUDA_EXCL and not slow"
        PROFILE_DEVICE=cuda
        ;;
    scenarios)
        TARGETS=(tests/scenarios)
        M_EXPR="$CPU_EXCL and not slow"
        PROFILE_DEVICE=cpu
        ;;
    scenarios-cuda)
        TARGETS=(tests/scenarios)
        M_EXPR="$CUDA_EXCL and not slow"
        PROFILE_DEVICE=cuda
        ;;
    perf)
        TARGETS=(tests/functional)
        M_EXPR="perf and not hardware and not large_mem and not native_float and not real_data"
        ;;
    hardware)
        TARGETS=(tests/hardware)
        M_EXPR="hardware or large_mem or audit"
        ;;
    *)
        echo "未知 profile: $PROFILE；可用: full|contracts|debug-core|debug-extended|debug-cuda|functional|functional-cuda|scenarios|scenarios-cuda|perf|hardware" >&2
        exit 2
        ;;
esac

if [[ -n "$PROFILE_DEVICE" ]]; then
    export CTPWA_DEVICE="$PROFILE_DEVICE"
fi
export CTPWA_QUIET="${CTPWA_QUIET:-1}"
export CTPWA_REPORT_JSON="${CTPWA_REPORT_JSON:-$ROOT/build/pytest-artifacts/run_tests-${PROFILE}.json}"
mkdir -p "$(dirname "$CTPWA_REPORT_JSON")"

echo "=========================================="
echo " ctpwa 测试门禁 (profile=$PROFILE, device=${CTPWA_DEVICE:-auto})"
echo "=========================================="

if $BUILD; then
    echo "[1/3] 编译..."
    MAX_JOBS="${MAX_JOBS:-4}" python3 setup.py build_ext --inplace 2>&1 | tail -3
else
    echo "[1/3] 跳过编译 (--no-build)"
fi

echo "[2/3] 运行测试 (pytest ${TARGETS[*]} ${M_EXPR:+-m \"$M_EXPR\"} ${EXTRA_ARGS[*]:-})..."
PYTEST_ARGS=("${TARGETS[@]}" --tb=short)
if [[ -n "$M_EXPR" ]]; then
    PYTEST_ARGS+=(-m "$M_EXPR")
fi
PYTEST_ARGS+=("${EXTRA_ARGS[@]}")
python3 -m pytest "${PYTEST_ARGS[@]}"

echo "[3/3] 测试全部通过 ✅"
