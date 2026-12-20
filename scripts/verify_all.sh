#!/usr/bin/env bash
# 一次跑完全部验收（CPU 门禁 + 设备纪律 + A/B 数值对照）
#
# 这是 doc/refactor-report.md 里那些证据的一键复现。默认只跑不需要 GPU 的部分；
# 加 --with-gpu 时在最后追加 GPU 门禁（单卡 run_tests_gpu.sh + 多卡 run_tests_multigpu.sh）
# 与 GPU A/B（需要真卡）。
#
# 失败现场/日志：全部写到 build/pytest-artifacts/verify-<runid>/（含每步完整日志与 A/B 产物）；
# CPU/GPU 测试的逐文件/逐批日志另保存在各自的 build/pytest-artifacts/{parallel,gpu,multigpu}-<runid>/。
#
# 用法：
#   bash scripts/verify_all.sh              # CPU：门禁 + 设备 + A/B
#   bash scripts/verify_all.sh --with-gpu   # 再加 GPU 门禁与 GPU A/B
#   SKIP_BUILD=1 bash scripts/verify_all.sh # 复用已有 .so
#   CTPWA_REQUIRE_MULTIGPU=1 bash scripts/verify_all.sh --with-gpu   # CI 双卡节点强制多卡门禁
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

WITH_GPU=0
[[ "${1:-}" == "--with-gpu" ]] && WITH_GPU=1

BASELINE_CPU="tests/baselines/fingerprint-baseline-v0.3.27.json"
BASELINE_GPU="tests/baselines/fingerprint-baseline-gpu-sm120.json"
RUNID="${CTPWA_ARTIFACT_RUN:-$(date +%Y%m%d-%H%M%S)}"
OUTDIR="${OUTDIR:-$ROOT/build/pytest-artifacts/verify-$RUNID}"
LOGDIR="$OUTDIR/logs"
mkdir -p "$LOGDIR"
rc_total=0

step() { printf '\n=== %s ===\n' "$1"; }
tail_log() {
    local f="$1" n="${2:-20}"
    if [[ -f "$f" ]]; then tail -n "$n" "$f" | sed 's/^/  /'; fi
}

# ---------- 1. CPU 构建 ----------
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    step "CPU 构建"
    CTPWA_BACKEND=cpu MAX_JOBS="${MAX_JOBS:-4}" python3 setup.py build_ext --inplace \
        > "$LOGDIR/cpu_build.log" 2>&1 \
        || { echo "❌ CPU 构建失败（$LOGDIR/cpu_build.log）"; tail_log "$LOGDIR/cpu_build.log" 30; exit 2; }
    echo "ok"
fi

# ---------- 2. 设备纪律（必须 0 违规）----------
step "设备纪律（scripts/check_device_calls.sh --strict）"
if bash scripts/check_device_calls.sh --strict > "$LOGDIR/device_calls.log" 2>&1; then
    tail -2 "$LOGDIR/device_calls.log"
else
    cat "$LOGDIR/device_calls.log"; rc_total=1
fi

# ---------- 2b. 分配出口棘轮 ----------
step "分配出口（scripts/check_alloc_calls.sh）"
if bash scripts/check_alloc_calls.sh > "$LOGDIR/alloc_calls.log" 2>&1; then
    grep -E "违规|通过" "$LOGDIR/alloc_calls.log" | tail -2
else
    cat "$LOGDIR/alloc_calls.log"; rc_total=1
fi

# ---------- 2c. output/ 纯度 ----------
step "output/ 纯度（scripts/check_output_purity.sh）"
if bash scripts/check_output_purity.sh > "$LOGDIR/output_purity.log" 2>&1; then
    tail -1 "$LOGDIR/output_purity.log"
else
    cat "$LOGDIR/output_purity.log"; rc_total=1
fi

# ---------- 3. CPU 门禁（并行逐文件：debug/functional/scenarios/contracts）----------
step "CPU 测试门禁（scripts/run_tests_parallel.sh）"
if bash scripts/run_tests_parallel.sh > "$LOGDIR/cpu_tests.log" 2>&1; then
    grep -E "^合计|门禁通过|现场目录" "$LOGDIR/cpu_tests.log" | tail -3
else
    tail_log "$LOGDIR/cpu_tests.log" 30; rc_total=1
fi

# ---------- 4. CPU A/B ----------
step "CPU A/B 指纹 vs v0.3.27"
( cd tests && python3 ../scripts/ab_fingerprint.py --out "$OUTDIR/fp_cpu.json" ) \
    > "$LOGDIR/ab_cpu_fingerprint.log" 2>&1
if python3 scripts/ab_fingerprint.py --compare "$BASELINE_CPU" "$OUTDIR/fp_cpu.json" \
        > "$OUTDIR/ab_cpu.txt" 2>&1; then
    tail -2 "$OUTDIR/ab_cpu.txt"
else
    cat "$OUTDIR/ab_cpu.txt"; rc_total=1
fi

# ---------- 5. host-only C++ 单测 ----------
step "host-only C++ 单测（衰变描述 / 置换拓扑）"
if bash tests/cpu_backend/build_and_run.sh > "$LOGDIR/host_tests.log" 2>&1; then
    grep -E "ALL PASSED|all checks passed" "$LOGDIR/host_tests.log" | tail -2
else
    tail_log "$LOGDIR/host_tests.log" 20; rc_total=1
fi

# ---------- 6. GPU（可选）----------
if [[ $WITH_GPU -eq 1 ]]; then
    step "GPU 单卡门禁（scripts/run_tests_gpu.sh）"
    SKIP_BUILD="${SKIP_BUILD:-0}" bash scripts/run_tests_gpu.sh > "$LOGDIR/gpu_tests.log" 2>&1
    if [[ $? -eq 0 ]]; then
        grep -E "✅|应收集|收集/执行|现场目录" "$LOGDIR/gpu_tests.log" | tail -4
    else
        tail_log "$LOGDIR/gpu_tests.log" 30; rc_total=1
    fi

    step "多卡常规门禁（scripts/run_tests_multigpu.sh）"
    # run_tests_gpu.sh 已按同一构建跑过 parity/results，这里跳过重复的两段，
    # 只做 provenance + tests/hardware/multigpu（需 2 卡；单卡 NOT_EVALUATED exit 0）。
    # --allow-partial：require 模式下显式登记 parity/results 已由上一段覆盖；
    # 本段 summary 记 PARTIAL 而不是 PASS（避免把分段结果当完整多卡门禁）。
    bash scripts/run_tests_multigpu.sh --skip-build --skip-parity --allow-partial \
        > "$LOGDIR/multigpu_tests.log" 2>&1
    if [[ $? -eq 0 ]]; then
        grep -E "NOT_EVALUATED|PARTIAL|多卡常规门禁通过|汇总|summary" "$LOGDIR/multigpu_tests.log" | tail -3
    else
        tail_log "$LOGDIR/multigpu_tests.log" 30; rc_total=1
    fi

    step "GPU A/B 指纹 vs v0.3.27（同架构基线）"
    ( cd tests && CTPWA_DEVICE=cuda python3 ../scripts/ab_fingerprint.py \
          --out "${OUTDIR}/fp_gpu.json" ) > "$LOGDIR/ab_gpu_fingerprint.log" 2>&1
    if [[ -f "$BASELINE_GPU" ]] && python3 scripts/ab_fingerprint.py \
            --compare "$BASELINE_GPU" "${OUTDIR}/fp_gpu.json" > "${OUTDIR}/ab_gpu.txt" 2>&1; then
        tail -2 "${OUTDIR}/ab_gpu.txt"
    else
        echo "（无 GPU 基线或对比失败：先在同一张卡上生成 baseline 指纹）"
        [[ -f "${OUTDIR}/ab_gpu.txt" ]] && cat "${OUTDIR}/ab_gpu.txt"
        rc_total=1
    fi
fi

echo
echo "产物目录: ${OUTDIR}"
echo "测试现场: build/pytest-artifacts/{parallel,gpu,multigpu}-<runid>/（失败/超时日志完整保留）"
if [[ $rc_total -ne 0 ]]; then
    echo "❌ 有检查未通过（完整日志见 ${LOGDIR}/）"
    exit 1
fi
echo "✅ 全部检查通过"
