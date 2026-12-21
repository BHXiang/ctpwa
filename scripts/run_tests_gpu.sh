#!/usr/bin/env bash
# GPU 单卡测试门禁（marker/目录驱动；≥2 卡时自动追加 multigpu parity/results）。
#
# 为什么单独一个脚本：CPU 门禁（run_tests_parallel.sh）在无卡机器上跑，
# GPU 路径需要：
#   1. 用当前卡的架构重编 _cuda.so（sm_86 的产物跑不了 sm_120 的卡）；
#   2. 分批/按文件进程隔离，避免单进程显存累积；
#   3. 用排除法选测试（不是 -m gpu 正选），并核对"应收集/实际执行/skip"清单；
#   4. 失败批次保留完整输出（不再 tail -20）；perf 三态/NOT_EVALUATED 单列。
#
# 用法：
#   bash scripts/run_tests_gpu.sh                          # 自动探测架构 + 全批次
#   TORCH_CUDA_ARCH_LIST=12.0 bash scripts/run_tests_gpu.sh
#   SKIP_BUILD=1 bash scripts/run_tests_gpu.sh             # 已有 _cuda.so 时跳过重编
#   GPU_INCLUDE_SLOW=1 bash scripts/run_tests_gpu.sh       # 含 slow 用例
#   bash scripts/run_tests_gpu.sh --include-slow
#   bash scripts/run_tests_gpu.sh --batch-target-sec 300   # 权重分批目标（默认 300s）
#   SKIP_BUILD=1 bash scripts/run_tests_gpu.sh --plan-only # 只收集 + 打印分批计划
#
# 不含：hardware 专项（40GB/多卡/audit/native float/real data）——见
#       scripts/run_tests_multigpu.sh / scripts/run_tests_float.sh / tests/hardware。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SKIP_BUILD="${SKIP_BUILD:-0}"
INCLUDE_SLOW="${GPU_INCLUDE_SLOW:-0}"
BATCH_TARGET_SEC="${GPU_BATCH_TARGET_SEC:-300}"
MAX_BATCHES="${GPU_MAX_BATCHES:-8}"
BATCH_WEIGHTS="${GPU_BATCH_WEIGHTS:-$ROOT/tests/baselines/gpu_batch_weights.json}"
BATCH_TIMEOUT="${GPU_BATCH_TIMEOUT:-1800}"
PLAN_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1; shift ;;
        --include-slow) INCLUDE_SLOW=1; shift ;;
        --batch-target-sec) BATCH_TARGET_SEC="${2:?}"; shift 2 ;;
        --max-batches) MAX_BATCHES="${2:?}"; shift 2 ;;
        --plan-only) PLAN_ONLY=1; shift ;;
        -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

ARCH="${TORCH_CUDA_ARCH_LIST:-}"
if [[ -z "$ARCH" ]]; then
    ARCH="$(python3 - <<'PY'
import torch
try:
    cap = torch.cuda.get_device_capability(0)
    print(f"{cap[0]}.{cap[1]}")
except Exception:
    print("8.6")
PY
)"
fi
echo "== GPU 门禁（arch=$ARCH, include_slow=$INCLUDE_SLOW） =="

RUNID="${CTPWA_ARTIFACT_RUN:-$(date +%Y%m%d-%H%M%S)}"
RUNDIR="$ROOT/build/pytest-artifacts/gpu-$RUNID"
REPORTDIR="$RUNDIR/reports"
LOGDIR="$RUNDIR/logs"
FAILDIR="$RUNDIR/failures"
mkdir -p "$REPORTDIR" "$LOGDIR" "$FAILDIR"
rm -f "$ROOT/build/test-artifacts/perf_smoke.json" 2>/dev/null || true

BUILDLOG="$RUNDIR/gpu-build.log"
if [[ "$SKIP_BUILD" != "1" ]]; then
    CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST="$ARCH" MAX_JOBS="${MAX_JOBS:-4}" \
        python3 setup.py build_ext --inplace > "$BUILDLOG" 2>&1 \
        || { echo "❌ CUDA 构建失败（见 $BUILDLOG）"; tail -30 "$BUILDLOG"; exit 2; }
fi

export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export CTPWA_DEVICE=cuda CTPWA_QUIET=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

python3 -c "import ctpwa; assert ctpwa.backend()=='cuda', getattr(ctpwa._internal,'FALLBACK_REASON','')" || {
    echo "❌ 后端不是 cuda（回退原因见上）"; exit 2; }
echo "✅ backend=cuda  build_info=$(python3 -c 'import ctpwa; print(ctpwa.build_info())')"

GPU_EXPR="not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data"
if [[ "$INCLUDE_SLOW" != "1" ]]; then
    GPU_EXPR="$GPU_EXPR and not slow"
fi
TARGETS=(tests/debug tests/functional tests/scenarios tests/contracts)

# ---- 1) 应收集清单（与 batch 完全相同的 marker 选择表达式） ----
# 注意放在 REPORTDIR 之外：REPORTDIR 只放各批次报告，供 aggregate --report-dir 聚合；
# 若 expected 也在其中，会被当成批次报告而掩盖某批漏收集。
EXPECT="$RUNDIR/expected.json"
echo
echo "== [1/4] 收集应跑清单（-m \"$GPU_EXPR\"） =="
CTPWA_REPORT_JSON="$EXPECT" timeout 600 python3 -m pytest --collect-only -q \
    "${TARGETS[@]}" -m "$GPU_EXPR" > "$RUNDIR/collect.log" 2>&1
COLLECT_RC=$?
if [[ $COLLECT_RC -ne 0 && $COLLECT_RC -ne 5 ]]; then
    echo "❌ 收集阶段失败（rc=$COLLECT_RC，见 $RUNDIR/collect.log）"
    tail -30 "$RUNDIR/collect.log"
    exit 2
fi
EXPECT_N=$(python3 -c "import json;d=json.load(open('$EXPECT'));print(len(d.get('collected',[])))" 2>/dev/null || echo "?")
echo "应收集: $EXPECT_N 个用例"
if ! [[ "$EXPECT_N" =~ ^[0-9]+$ ]] || (( EXPECT_N == 0 )); then
    echo "❌ 应收集清单为空/无法读取（$EXPECT，见 $RUNDIR/collect.log）"
    tail -20 "$RUNDIR/collect.log" 2>/dev/null || true
    exit 2
fi

# ---- 2) 权重分批（耗时权重 LPT；新文件自动纳入，不维护手工选择清单） ----
# 不再用"每 8 文件一批"：functional 尾部重文件（toymc/static_baseline/runtime/
# write_robustness）曾落进同一批 → 单批 9:07，而轻批仅 1min。现在按
# tests/baselines/gpu_batch_weights.json（RTX 5060 实测/估算秒数）贪心装箱，
# 重文件 >=0.55×target 单独成批，轻文件回填；新文件默认按 test 数估算，自动纳入。
# 总耗时由测试工作量决定（顺序执行），权重分批主要改善单批时长/失败定位；
# 每个测试文件仍只跑一次，批次间进程隔离。
PLAN_TSV="$RUNDIR/batch_plan.tsv"
{
    echo -e "contracts\t0\ttests/contracts"
    echo -e "debug\t0\ttests/debug"
    python3 "$ROOT/scripts/plan_gpu_batches.py" --root "$ROOT" --domain functional \
        --prefix functional --target-sec "$BATCH_TARGET_SEC" --max-batches "$MAX_BATCHES" \
        --weights "$BATCH_WEIGHTS" --out "$RUNDIR/batch_plan-functional.json"
    python3 "$ROOT/scripts/plan_gpu_batches.py" --root "$ROOT" --domain scenarios \
        --prefix scenarios --target-sec "$BATCH_TARGET_SEC" --max-batches "$MAX_BATCHES" \
        --weights "$BATCH_WEIGHTS" --out "$RUNDIR/batch_plan-scenarios.json"
} > "$PLAN_TSV"
BATCH_NAMES=()
BATCH_FILES_ARR=()
BATCH_WEIGHTS_ARR=()
while IFS=$'\t' read -r bname bweight bfiles; do
    [[ -z "$bname" ]] && continue
    BATCH_NAMES+=("$bname")
    BATCH_WEIGHTS_ARR+=("$bweight")
    BATCH_FILES_ARR+=("$bfiles")
done < "$PLAN_TSV"

echo
echo "== [2/4] 分批运行（${#BATCH_NAMES[@]} 批） =="
echo "分批计划（权重 target=${BATCH_TARGET_SEC}s，权重表 $BATCH_WEIGHTS；详见 $PLAN_TSV）:"
for idx in "${!BATCH_NAMES[@]}"; do
    nfiles=$(wc -w <<< "${BATCH_FILES_ARR[$idx]}")
    echo "  ${BATCH_NAMES[$idx]}  weight=${BATCH_WEIGHTS_ARR[$idx]}s  files=$nfiles"
done
if [[ "$PLAN_ONLY" == "1" ]]; then
    echo "PLAN_ONLY：只收集+打印分批计划，不执行测试（计划 $PLAN_TSV）"
    exit 0
fi
FAILS=0
BATCH_RC_JSON="$RUNDIR/batch_rc.tsv"
: > "$BATCH_RC_JSON"
for idx in "${!BATCH_NAMES[@]}"; do
    name="${BATCH_NAMES[$idx]}"
    files="${BATCH_FILES_ARR[$idx]}"
    log="$LOGDIR/$name.log"
    rep="$REPORTDIR/$name.json"
    printf '%-14s (w=%ss) ' "$name" "${BATCH_WEIGHTS_ARR[$idx]}"
    t0=$(date +%s)
    CTPWA_REPORT_JSON="$rep" timeout "$BATCH_TIMEOUT" python3 -m pytest $files \
        -q --no-header -p no:cacheprovider --tb=short -ra -m "$GPU_EXPR" \
        > "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    summary=$(grep -E "passed|failed|error|skipped|xfailed|xpassed|no tests ran" "$log" | tail -1)
    echo "$summary (${t1}-${t0}=$((t1 - t0))s, rc=$rc)"
    echo -e "$name\t$rc\t$((t1 - t0))" >> "$BATCH_RC_JSON"
    if [[ $rc -ne 0 && $rc -ne 5 ]]; then
        FAILS=$((FAILS + 1))
        echo "  !! 批次失败：完整日志保留在 $log"
        tail -25 "$log" | sed 's/^/     /'
        cp -f "$log" "$FAILDIR/$name.log" 2>/dev/null || true
    else
        rm -f "$log"
    fi
done

# ---- 3) 核对收集/执行/skip 清单 + perf 三态 ----
echo
echo "== [3/4] 收集/执行/skip 清单核对 =="
AGG_ARGS=(--expect "$EXPECT" --report-dir "$REPORTDIR" --label "gpu-single-card"
          --out "$RUNDIR/summary.json")
if [[ "${CTPWA_PERF_STRICT:-0}" == "1" ]]; then
    AGG_ARGS+=(--require-perf-pass)
fi
AGG_RC=0
python3 "$ROOT/scripts/aggregate_test_reports.py" "${AGG_ARGS[@]}" || AGG_RC=$?
if [[ $AGG_RC -ne 0 ]]; then
    FAILS=$((FAILS + 1))
fi
PERF_STATUS=$(python3 -c "import json;print(json.load(open('$RUNDIR/summary.json')).get('perf_status') or 'NOT_RECORDED')" 2>/dev/null || echo "?")
echo "perf 三态: ${PERF_STATUS}（NOT_EVALUATED / NOT_RECORDED 不算 PASS；strict/release 需 PASS）"

# ---- 4) 多卡一致性（单卡自动跳过；双卡时 1 卡 vs N 卡） ----
echo
echo "== [4/4] 多卡一致性/派生量（单卡自动跳过；双卡门禁见 run_tests_multigpu.sh） =="
for entry in "多卡一致性:$ROOT/scripts/cluster/multigpu_parity.py" \
             "多卡派生量:$ROOT/scripts/cluster/multigpu_results.py"; do
    name="${entry%%:*}"
    script="${entry#*:}"
    log="$LOGDIR/${name//[^A-Za-z0-9_]/_}.log"
    printf '%-16s ' "$name"
    timeout 3600 python3 "$script" > "$log" 2>&1
    rc=$?
    line=$(grep -E "多卡一致|多卡派生量一致|跳过|不一致|失败|FAIL" "$log" | tail -1)
    echo "${line:-rc=$rc}"
    if [[ $rc -ne 0 ]]; then
        FAILS=$((FAILS + 1))
        echo "  !! 失败日志保留在 $log"
        tail -20 "$log" | sed 's/^/     /'
        cp -f "$log" "$FAILDIR/" 2>/dev/null || true
    else
        rm -f "$log"
    fi
done

echo
echo "未跑：hardware/（large_mem/multigpu/audit/native_float/real_data）；cpu_only 用例（CPU 门禁覆盖）"
echo "现场目录: $RUNDIR"
if [[ $FAILS -ne 0 ]]; then
    echo "❌ GPU 门禁失败：$FAILS 项有问题"
    exit 1
fi
if [[ "$PERF_STATUS" == "PASS" ]]; then
    echo "✅ GPU 门禁通过（perf=PASS；单卡 debug/functional/scenarios/contracts 通用测试；多卡常规门禁请另跑 scripts/run_tests_multigpu.sh）"
else
    echo "✅ GPU 通用测试门禁通过（perf=${PERF_STATUS}，未形成性能通过结论；多卡常规门禁请另跑 scripts/run_tests_multigpu.sh）"
fi
