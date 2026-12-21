#!/usr/bin/env bash
# 多 GPU 常规门禁（doc/pytest-development-guide.md §7.4 / §9.2）。
#
# 只测"卡数增量"：multigpu_parity（NLL+全梯度）+ multigpu_results（派生量）+
# tests/hardware/multigpu（事件切分/空分片/batch cap/write restore/派生量/状态等，
# 约 8-12 例）。全量 2 卡 pytest 留 nightly/merge。
#
# 退出语义：
#   * 未设 --require-multigpu（或 CTPWA_REQUIRE_MULTIGPU=1）且可见卡数 < 期望：
#       报告 NOT_EVALUATED，退出 0；不得声称"多卡通过"。
#   * 设了 require 但卡数 < 期望：门禁失败，非零退出。
#   * 双卡 profile 中任何 multigpu 用例 skip：门禁失败（要求 skip=0、收集=执行）。
#   * 超软预算/阶段超时：记 TIMEOUT，不算通过也不算普通 skip，保留阶段现场与完整日志。
#   * 用 --skip-parity / --skip-pytest 只跑部分阶段：status=PARTIAL（绝不写 PASS）；
#     require 模式下还必须显式给 --allow-partial（例如 verify_all 已在单卡门禁
#     跑过 parity/results），否则按门禁失败退出。
#
# 用法：
#   bash scripts/run_tests_multigpu.sh                        # 单卡：NOT_EVALUATED/0
#   bash scripts/run_tests_multigpu.sh --require-multigpu     # CI 双卡节点门禁
#   bash scripts/run_tests_multigpu.sh --expected-gpus 2 --budget-min 20
#   CTPWA_EXPECT_PROVENANCE=build/prov.json bash scripts/run_tests_multigpu.sh --require-multigpu
#   CTPWA_REQUIRE_SAME_HARDWARE=1 ...                        # provenance 严格同卡/同架构
#   --skip-build / --skip-parity / --skip-pytest（调试/分段；部分阶段 → PARTIAL）
#   --allow-partial（require 模式下显式允许 --skip-*；仅用于上层已覆盖被跳阶段）
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REQUIRE="${CTPWA_REQUIRE_MULTIGPU:-0}"
EXPECTED_GPUS="${CTPWA_EXPECTED_GPUS:-2}"
BUDGET_MIN="${MULTIGPU_BUDGET_MIN:-20}"
EXPECT_PROVENANCE="${CTPWA_EXPECT_PROVENANCE:-}"
SKIP_BUILD=0
SKIP_PARITY=0
SKIP_PYTEST=0
ALLOW_PARTIAL="${CTPWA_ALLOW_PARTIAL:-0}"
INCLUDE_SLOW=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --require-multigpu) REQUIRE=1; shift ;;
        --expected-gpus) EXPECTED_GPUS="${2:?}"; shift 2 ;;
        --budget-min) BUDGET_MIN="${2:?}"; shift 2 ;;
        --expect-provenance) EXPECT_PROVENANCE="${2:?}"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-parity) SKIP_PARITY=1; shift ;;
        --skip-pytest) SKIP_PYTEST=1; shift ;;
        --allow-partial) ALLOW_PARTIAL=1; shift ;;
        --include-slow) INCLUDE_SLOW=1; shift ;;
        -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

RUNID="${CTPWA_ARTIFACT_RUN:-$(date +%Y%m%d-%H%M%S)}"
RUNDIR="$ROOT/build/pytest-artifacts/multigpu-$RUNID"
LOGDIR="$RUNDIR/logs"
REPORTDIR="$RUNDIR/reports"
mkdir -p "$LOGDIR" "$REPORTDIR"
STAGES_TSV="$RUNDIR/stages.tsv"
: > "$STAGES_TSV"
SUMMARY="$RUNDIR/summary.json"
PROV="$RUNDIR/provenance.json"
START_TS=$(date +%s)
BUDGET_SEC=$((BUDGET_MIN * 60))
export PYTHONPATH="${ROOT}:${ROOT}/tests${PYTHONPATH:+:$PYTHONPATH}"
export CTPWA_QUIET=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

write_summary() {
    local status="$1" reason="$2"
    STATUS="$status" REASON="$reason" SUMMARY="$SUMMARY" STAGES_TSV="$STAGES_TSV" \
    PROV="$PROV" EXPECTED_GPUS="$EXPECTED_GPUS" REQUIRE="$REQUIRE" \
    ALLOW_PARTIAL="$ALLOW_PARTIAL" \
    BUDGET_MIN="$BUDGET_MIN" START_TS="$START_TS" RUNDIR="$RUNDIR" \
    python3 - <<'PY'
import json, os, time
stages = []
p = os.environ["STAGES_TSV"]
if os.path.exists(p):
    for line in open(p, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 4:
            stages.append({"name": parts[0], "status": parts[1], "rc": int(parts[2]),
                           "elapsed_sec": int(parts[3]),
                           "log": parts[4] if len(parts) > 4 else None})
prov = None
try:
    prov = json.load(open(os.environ["PROV"], encoding="utf-8"))
except Exception:
    pass
payload = {
    "schema": 1,
    "status": os.environ["STATUS"],
    "reason": os.environ["REASON"],
    "require_multigpu": os.environ["REQUIRE"] == "1",
    "allow_partial": os.environ["ALLOW_PARTIAL"] == "1",
    "expected_gpus": int(os.environ["EXPECTED_GPUS"]),
    "budget_min": float(os.environ["BUDGET_MIN"]),
    "elapsed_sec": int(time.time()) - int(os.environ["START_TS"]),
    "stages": stages,
    "provenance": prov,
    "artifacts_dir": os.environ["RUNDIR"],
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
open(os.environ["SUMMARY"], "w", encoding="utf-8").write(
    json.dumps(payload, indent=2, ensure_ascii=False))
print(f"[multigpu] summary -> {os.environ['SUMMARY']} status={payload['status']}")
PY
}

record_stage() { echo -e "$1\t$2\t$3\t$4\t$5" >> "$STAGES_TSV"; }

visible_gpus() {
    python3 - <<'PY'
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
}

GPU_COUNT=$(visible_gpus)
echo "== 多卡门禁（可见卡数=$GPU_COUNT, 期望=$EXPECTED_GPUS, require=$REQUIRE, budget=${BUDGET_MIN}min） =="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L 2>&1 | sed 's/^/  /' || true
fi

# ---- 0) 卡数不足：区分本地 NOT_EVALUATED 与 CI require 失败 ----
if (( GPU_COUNT < EXPECTED_GPUS )); then
    python3 -m support.provenance --out "$PROV" > "$LOGDIR/provenance.log" 2>&1 || true
    if [[ "$REQUIRE" == "1" ]]; then
        echo "❌ 要求 $EXPECTED_GPUS 张 GPU，实际仅可见 $GPU_COUNT 张（nvidia-smi/CUDA_VISIBLE_DEVICES 见上）"
        write_summary FAIL "require-multigpu 但可见卡数 $GPU_COUNT < 期望 $EXPECTED_GPUS"
        exit 2
    fi
    echo "多卡: NOT_EVALUATED（可见卡数 $GPU_COUNT < 期望 $EXPECTED_GPUS；未设 require）"
    echo "说明：单卡覆盖不等于多卡通过；多卡未验证。"
    write_summary NOT_EVALUATED "可见卡数 $GPU_COUNT < 期望 $EXPECTED_GPUS 且未设 require；多卡未验证"
    exit 0
fi

# ---- 1) 构建 + provenance（防测错版本/旧 .so/架构不匹配） ----
if [[ "$SKIP_BUILD" != "1" ]]; then
    ARCH="${TORCH_CUDA_ARCH_LIST:-$(python3 - <<'PY'
import torch
try:
    c = torch.cuda.get_device_capability(0); print(f"{c[0]}.{c[1]}")
except Exception:
    print("8.6")
PY
)}"
    echo "== [1/5] 构建 CUDA 后端（arch=$ARCH） =="
    BUILDLOG="$LOGDIR/build.log"
    CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST="$ARCH" MAX_JOBS="${MAX_JOBS:-4}" \
        python3 setup.py build_ext --inplace > "$BUILDLOG" 2>&1
    brc=$?
    record_stage build "$([[ $brc -eq 0 ]] && echo PASS || echo FAIL)" "$brc" "$(( $(date +%s) - START_TS ))" "$BUILDLOG"
    if [[ $brc -ne 0 ]]; then
        echo "❌ CUDA 构建失败（完整日志 $BUILDLOG）"; tail -30 "$BUILDLOG"
        write_summary FAIL "CUDA 构建失败 rc=$brc"
        exit 2
    fi
fi

echo "== [2/5] provenance 校验 =="
PROV_ARGS=(--out "$PROV" --require-cuda --min-gpus "$EXPECTED_GPUS")
if [[ -n "$EXPECT_PROVENANCE" ]]; then
    PROV_ARGS+=(--expect "$EXPECT_PROVENANCE")
fi
if [[ "${CTPWA_REQUIRE_SAME_HARDWARE:-0}" == "1" ]]; then
    PROV_ARGS+=(--require-same-hardware)
fi
python3 -m support.provenance "${PROV_ARGS[@]}" > "$LOGDIR/provenance.log" 2>&1
prc=$?
record_stage provenance "$([[ $prc -eq 0 ]] && echo PASS || echo FAIL)" "$prc" "$(( $(date +%s) - START_TS ))" "$LOGDIR/provenance.log"
cat "$LOGDIR/provenance.log"
if [[ $prc -ne 0 ]]; then
    echo "❌ provenance 校验失败（见 $LOGDIR/provenance.log）"
    write_summary FAIL "provenance 校验失败 rc=$prc"
    exit 2
fi

# 软预算/阶段超时检查
budget_left() {
    local now; now=$(date +%s)
    echo $(( BUDGET_SEC - (now - START_TS) ))
}
run_stage() {
    local name="$1"; shift
    local log="$LOGDIR/$name.log"
    local left; left=$(budget_left)
    if (( left <= 5 )); then
        echo "TIMEOUT: 超出软预算 ${BUDGET_MIN}min（当前 stage=$name）"
        record_stage "$name" TIMEOUT 124 "$(( $(date +%s) - START_TS ))" "$log"
        return 124
    fi
    local t0; t0=$(date +%s)
    printf '%-24s ' "$name"
    timeout "$left" "$@" > "$log" 2>&1
    local rc=$?
    local t1; t1=$(date +%s)
    if [[ $rc -eq 124 ]]; then
        echo "TIMEOUT (budget ${BUDGET_MIN}min 用尽, stage=$name)"
        record_stage "$name" TIMEOUT "$rc" "$(( t1 - START_TS ))" "$log"
    elif [[ $rc -eq 0 ]]; then
        echo "OK (${t1}-${t0}=$((t1 - t0))s)"
        record_stage "$name" PASS "$rc" "$(( t1 - START_TS ))" "$log"
    else
        echo "FAIL rc=$rc（完整日志 $log）"
        tail -20 "$log" | sed 's/^/  /'
        record_stage "$name" FAIL "$rc" "$(( t1 - START_TS ))" "$log"
    fi
    return $rc
}

# ---- 3) 脚本：1 卡 vs N 卡 NLL/梯度 + 派生量 ----
if [[ "$SKIP_PARITY" != "1" ]]; then
    DID_PARITY=1
    echo "== [3/5] multigpu_parity / multigpu_results =="
    run_stage parity python3 "$ROOT/scripts/cluster/multigpu_parity.py"
    rc_parity=$?
    if [[ $rc_parity -eq 124 ]]; then
        echo "TIMEOUT: 停在 parity 阶段；已完成阶段见 $STAGES_TSV"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null | tee -a "$LOGDIR/timeout-context.log" || true
        write_summary TIMEOUT "parity 阶段超时/超预算（budget=${BUDGET_MIN}min）"
        exit 124
    elif [[ $rc_parity -ne 0 ]]; then
        write_summary FAIL "multigpu_parity 失败 rc=$rc_parity"
        exit 1
    fi
    run_stage results python3 "$ROOT/scripts/cluster/multigpu_results.py"
    rc_results=$?
    if [[ $rc_results -eq 124 ]]; then
        echo "TIMEOUT: 停在 results 阶段；已完成阶段见 $STAGES_TSV"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null | tee -a "$LOGDIR/timeout-context.log" || true
        write_summary TIMEOUT "multigpu_results 阶段超时/超预算（budget=${BUDGET_MIN}min）"
        exit 124
    elif [[ $rc_results -ne 0 ]]; then
        write_summary FAIL "multigpu_results 失败 rc=$rc_results"
        exit 1
    fi
else
    DID_PARITY=0
    echo "== [3/5] 跳过 parity/results (--skip-parity) =="
fi

# ---- 4) pytest tests/hardware/multigpu（要求 skip=0、收集=执行） ----
if [[ "$SKIP_PYTEST" != "1" ]]; then
    DID_PYTEST=1
    echo "== [4/5] pytest tests/hardware/multigpu（multigpu skip 必须为 0） =="
    M_EXPR="multigpu and not slow"
    if [[ "$INCLUDE_SLOW" == "1" ]]; then
        M_EXPR="multigpu"
    fi
    MREP="$REPORTDIR/multigpu.json"
    left=$(budget_left)
    if (( left <= 5 )); then
        echo "TIMEOUT: 超出软预算 ${BUDGET_MIN}min（当前 stage=multigpu-pytest）"
        record_stage multigpu-pytest TIMEOUT 124 "$(( $(date +%s) - START_TS ))" "$LOGDIR/multigpu-pytest.log"
        write_summary TIMEOUT "multigpu pytest 阶段超时/超预算（budget=${BUDGET_MIN}min）"
        exit 124
    fi
    t0=$(date +%s)
    CTPWA_REPORT_JSON="$MREP" timeout "$left" \
        python3 -m pytest tests/hardware/multigpu -m "$M_EXPR" \
        -q --no-header -p no:cacheprovider --tb=short -ra \
        > "$LOGDIR/multigpu-pytest.log" 2>&1
    mrc=$?
    t1=$(date +%s)
    if [[ $mrc -eq 124 ]]; then
        echo "TIMEOUT: pytest 阶段超时/超预算"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null | tee -a "$LOGDIR/timeout-context.log" || true
        record_stage multigpu-pytest TIMEOUT "$mrc" "$(( t1 - START_TS ))" "$LOGDIR/multigpu-pytest.log"
        write_summary TIMEOUT "multigpu pytest 超时/超预算（budget=${BUDGET_MIN}min，stage=multigpu-pytest）"
        exit 124
    fi
    tail -5 "$LOGDIR/multigpu-pytest.log"
    if [[ $mrc -eq 0 && ! -f "$MREP" ]]; then
        echo "❌ pytest 报告未生成（$MREP）；无法核对收集/执行/skip 清单"
        record_stage multigpu-pytest FAIL 2 "$(( t1 - START_TS ))" "$LOGDIR/multigpu-pytest.log"
        write_summary FAIL "multigpu pytest 报告缺失"
        exit 1
    fi
    AGG_RC=0
    python3 "$ROOT/scripts/aggregate_test_reports.py" \
        --report "$MREP" --label "multigpu-pytest" --require-no-skip \
        --out "$RUNDIR/pytest-summary.json" || AGG_RC=$?
    record_stage multigpu-pytest "$([[ $mrc -eq 0 && $AGG_RC -eq 0 ]] && echo PASS || echo FAIL)" "$mrc" "$(( t1 - START_TS ))" "$LOGDIR/multigpu-pytest.log"
    if [[ $mrc -ne 0 || $AGG_RC -ne 0 ]]; then
        echo "❌ 多卡 pytest 门禁失败（rc=$mrc, aggregate_rc=$AGG_RC；日志 $LOGDIR/multigpu-pytest.log）"
        write_summary FAIL "multigpu pytest 失败或缺项/skip（rc=$mrc, aggregate_rc=$AGG_RC）"
        exit 1
    fi
else
    DID_PYTEST=0
    echo "== [4/5] 跳过 multigpu pytest (--skip-pytest) =="
fi

if (( DID_PARITY == 0 && DID_PYTEST == 0 )); then
    echo "多卡: NOT_EVALUATED（--skip-parity 与 --skip-pytest 同时给出，未执行任何多卡检查）"
    if [[ "$REQUIRE" == "1" ]]; then
        write_summary FAIL "require-multigpu 但 --skip-parity/--skip-pytest 跳过了全部多卡检查"
        exit 2
    fi
    write_summary NOT_EVALUATED "所有多卡检查阶段被 --skip-* 跳过；未形成多卡结论"
    exit 0
fi

# ---- 5) 预算检查与完成 ----
ELAPSED=$(( $(date +%s) - START_TS ))
if (( ELAPSED > BUDGET_SEC )); then
    echo "⚠️ 已超过软预算 ${BUDGET_MIN}min（耗时 ${ELAPSED}s），记 TIMEOUT 而不算通过"
    write_summary TIMEOUT "总耗时 ${ELAPSED}s 超过软预算 ${BUDGET_MIN}min"
    exit 124
fi
SKIPPED_STAGES=""
[[ "$DID_PARITY" == "0" ]] && SKIPPED_STAGES+="parity/results(跳过) "
[[ "$DID_PYTEST" == "0" ]] && SKIPPED_STAGES+="multigpu-pytest(跳过) "
if [[ -n "$SKIPPED_STAGES" ]]; then
    if [[ "$REQUIRE" == "1" && "$ALLOW_PARTIAL" != "1" ]]; then
        echo "❌ require-multigpu 但跳过了阶段: $SKIPPED_STAGES（需完整多卡检查；"
        echo "   若上层已跑过被跳阶段请显式传 --allow-partial）"
        write_summary FAIL "require-multigpu 但跳过阶段: $SKIPPED_STAGES（未给 --allow-partial；不是完整多卡通过）"
        exit 2
    fi
    echo "== [5/5] 多卡常规门禁部分执行（耗时 ${ELAPSED}s / 软预算 ${BUDGET_MIN}min；跳过: $SKIPPED_STAGES） =="
    echo "⚠️ status=PARTIAL：已跑阶段通过，但跳过了 $SKIPPED_STAGES —— 不得当作完整多卡 PASS"
    write_summary PARTIAL "已执行阶段通过（elapsed=${ELAPSED}s）；跳过阶段: $SKIPPED_STAGES；不是完整多卡 PASS"
    exit 0
fi
echo "== [5/5] 多卡常规门禁已跑阶段通过（耗时 ${ELAPSED}s / 软预算 ${BUDGET_MIN}min）${SKIPPED_STAGES:+；跳过: $SKIPPED_STAGES} =="
write_summary PASS "已执行阶段通过（elapsed=${ELAPSED}s）${SKIPPED_STAGES:+；跳过阶段: $SKIPPED_STAGES}"
exit 0
