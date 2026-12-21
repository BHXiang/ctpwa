#!/usr/bin/env bash
# 并行逐文件 CPU 测试门禁（debug/functional/scenarios/contracts；硬件专项默认不跑）。
#
# 用法:
#   bash scripts/run_tests_parallel.sh                       # 全部非 hardware 测试
#   JOBS=3 bash scripts/run_tests_parallel.sh                # 控制并发
#   bash scripts/run_tests_parallel.sh tests/debug           # 指定目录/文件
#
# 特性（doc/pytest-development-guide.md §5.4/§9.2）：
#   * 通过文件日志可删；失败/超时/崩溃保留完整 stdout-stderr 日志与 meta
#     （build/pytest-artifacts/parallel-<run>/logs|failures/），不用 --tb=no；
#   * 每文件写 pytest session report（收集/执行/skip 清单）并汇总核对；
#   * 崩溃/超时算失败（段错误时 pytest 不打印 "N failed"）。
#
# 输出：逐文件表（PASS/FAIL/SKIP/ERR/TIME/RC）、合计、失败清单与产物目录。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-5}"
RUNID="${CTPWA_ARTIFACT_RUN:-$(date +%Y%m%d-%H%M%S)}"
RUNDIR="$ROOT/build/pytest-artifacts/parallel-$RUNID"
LOGDIR="$RUNDIR/logs"
REPORTDIR="$RUNDIR/reports"
LINEDIR="$RUNDIR/lines"
FAILDIR="$RUNDIR/failures"
mkdir -p "$LOGDIR" "$REPORTDIR" "$LINEDIR" "$FAILDIR"

cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export CTPWA_DEVICE="${CTPWA_DEVICE:-cpu}"
export CTPWA_QUIET="${CTPWA_QUIET:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PER_FILE_TIMEOUT="${PER_FILE_TIMEOUT:-900}"

# 预检：能 import 才继续（.so 缺符号时 pytest 会给出大量 usage error）。
if ! python3 -c "import ctpwa; ctpwa.backend()" >/dev/null 2>&1; then
    echo "❌ ctpwa 无法加载（多半是 .so 缺符号 / 构建不完整）："
    python3 -c "import ctpwa" 2>&1 | tail -3
    exit 2
fi

if [[ $# -gt 0 ]]; then
    ROOTS=("$@")
else
    ROOTS=(tests/debug tests/functional tests/scenarios tests/contracts)
fi
FILES=()
while IFS= read -r f; do
    [[ -n "$f" ]] && FILES+=("$f")
done < <(find "${ROOTS[@]}" -name 'test_*.py' -type f 2>/dev/null | sort)
if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "❌ 没有找到测试文件（roots: ${ROOTS[*]}）"
    exit 2
fi

run_one() {
    f="$1"
    local t0=$(date +%s)
    local safe="${f//\//__}"
    local log="$LOGDIR/$safe.log"
    local rep="$REPORTDIR/$safe.json"
    local line_file="$LINEDIR/$safe.line"
    local cmd="python3 -m pytest $f -q --no-header -p no:cacheprovider --tb=short -ra"
    CTPWA_REPORT_JSON="$rep" timeout "$PER_FILE_TIMEOUT" \
        python3 -m pytest "$f" -q --no-header -p no:cacheprovider --tb=short -ra \
        > "$log" 2>&1
    local rc=$?
    local t1=$(date +%s)
    local line
    line=$(grep -E "passed|failed|error|skipped|xfailed|xpassed" "$log" | tail -1)
    local p fl s e
    p=$(echo "$line" | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+'); p=${p:-0}
    fl=$(echo "$line" | grep -oE '[0-9]+ failed' | grep -oE '[0-9]+'); fl=${fl:-0}
    s=$(echo "$line" | grep -oE '[0-9]+ skipped' | grep -oE '[0-9]+'); s=${s:-0}
    e=$(echo "$line" | grep -oE '[0-9]+ errors?' | grep -oE '[0-9]+'); e=${e:-0}
    printf '%-52s %4s %4s %4s %4s %5ss %s\n' "$f" "$p" "$fl" "$s" "$e" "$((t1 - t0))" "$rc" \
        > "$line_file"

    # 失败/超时/崩溃保留现场；通过则删日志（report 仍保留供汇总）。
    if [[ $rc -ne 0 && $rc -ne 5 ]]; then
        local meta="$FAILDIR/$safe.meta.json"
        python3 - "$f" "$cmd" "$rc" "$((t1 - t0))" "$log" "$meta" <<'PY' || true
import json, sys, datetime
import torch, ctpwa
f, cmd, rc, elapsed, logp, meta = sys.argv[1:7]
try:
    info = dict(ctpwa.build_info())
except Exception as exc:
    info = {"error": f"{type(exc).__name__}: {exc}"}
payload = {
    "file": f, "command": cmd, "rc": int(rc), "elapsed_sec": int(elapsed),
    "log": logp, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    "backend": ctpwa.backend(), "build_info": info,
    "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
    "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    "omp_num_threads": __import__("os").environ.get("OMP_NUM_THREADS"),
    "cwd": __import__("os").getcwd(),
}
open(meta, "w", encoding="utf-8").write(json.dumps(payload, indent=2, ensure_ascii=False))
PY
    else
        rm -f "$log"
    fi
}
export -f run_one
export LOGDIR REPORTDIR LINEDIR FAILDIR PER_FILE_TIMEOUT

printf '并行运行 %d 个测试文件（JOBS=%s, device=%s）...\n' "${#FILES[@]}" "$JOBS" "$CTPWA_DEVICE"
printf '%s\0' "${FILES[@]}" | xargs -0 -P "${JOBS}" -I{} bash -c 'run_one "$@"' _ {}

TABLE="$RUNDIR/table.txt"
{ printf '%-52s %4s %4s %4s %4s %6s %s\n' FILE PASS FAIL SKIP ERR TIME RC
  cat "$LINEDIR"/*.line | sort; } > "$TABLE"
cat "$TABLE"

# 汇总每个文件的 report（收集/执行/skip 清单）
AGG_RC=0
python3 "$ROOT/scripts/aggregate_test_reports.py" \
    --report-dir "$REPORTDIR" --label "parallel-cpu" \
    --out "$RUNDIR/summary.json" || AGG_RC=$?

read -r P F E S < <(awk 'NR>1 {p+=$2; f+=$3; s+=$4; e+=$5}
     END {printf "%d %d %d %d\n", p, f, e, s}' "$TABLE")
CRASH=$(awk 'NR>1 && $7 != 0 && $7 != 1 && $7 != 5 {n++} END {print n+0}' "$TABLE")
TIMEOUT=$(awk 'NR>1 && $7 == 124 {n++} END {print n+0}' "$TABLE")
echo
echo "合计: passed=$P failed=$F skipped=$S errors=$E 异常退出=$CRASH 超时=$TIMEOUT"
echo "逐文件表: $TABLE"
echo "现场目录: $RUNDIR"

if (( F > 0 || E > 0 || CRASH > 0 || AGG_RC != 0 )); then
    echo "❌ 门禁失败: failed=$F errors=$E 异常退出(含段错误/超时)=$CRASH（passed=$P）"
    awk 'NR>1 && $7 != 0 && $7 != 1 && $7 != 5 {printf "   !! %-50s rc=%s\n", $1, $7}' "$TABLE"
    if [[ -d "$FAILDIR" ]] && compgen -G "$FAILDIR/*.meta.json" > /dev/null; then
        echo "失败现场（完整日志 + meta）:"
        for m in "$FAILDIR"/*.meta.json; do
            echo "   $m"
        done
    fi
    exit 1
fi
echo "✅ 门禁通过: passed=$P failed=0 errors=0"
