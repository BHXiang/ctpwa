#!/bin/bash
# 集群 tests/ + cluster 工具同步（repo 为唯一权威；集群可访问 GitHub 时优先 git pull）
#
# 模式:
#   ./sync_to_cluster.sh pack     # (默认) 生成 build/cluster-sync/（tests/ + scripts/cluster/），自行上传
#   ./sync_to_cluster.sh push     # 直接 rsync 到集群（需配置 CLUSTER_ROOT 且 ssh 可用）
#   ./sync_to_cluster.sh pull     # 从集群拉回 log_*.out 到 ./logs/
#
# 目录布局与 repo 一致（集群上是 git 仓库时的同一结构）：
#   <CLUSTER_ROOT>/tests/           <- repo tests/ 全套（排除缓存/生成物）
#   <CLUSTER_ROOT>/scripts/cluster/ <- 本目录全部工具（job_validate_all.sh 等按此路径定位）
#   <CLUSTER_ROOT>/log_*.out        <- sbatch 日志（在 CTPWA_ROOT 下提交时）
set -eu

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REPO_TESTS="$REPO_ROOT/tests"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${CLUSTER_ROOT:-}" ]; then
    if [ -n "${CLUSTER_TESTS:-}" ]; then
        CLUSTER_ROOT="${CLUSTER_TESTS%/tests}"   # 兼容只给 CLUSTER_TESTS 的旧用法
    else
        CLUSTER_ROOT="bhxiang@lxlogin.ihep.ac.cn:/hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa"
    fi
fi
CLUSTER_TESTS="${CLUSTER_TESTS:-$CLUSTER_ROOT/tests}"
CLUSTER_TOOLS="${CLUSTER_TOOLS:-$CLUSTER_ROOT/scripts/cluster}"
STAGE="$REPO_ROOT/build/cluster-sync"
TOOLS="job_validate_all.sh debug_tests.sh job_sanitize.sh mem_probe.py perf_probe.py ff_eff_probe.py multigpu_parity.py multigpu_results.py"
EXCLUDES="--exclude=_gen_* --exclude=.pytest_cache --exclude=__pycache__ --exclude=outputs --exclude=*.root"

MODE="${1:-pack}"

pack() {
    rm -rf "$STAGE"
    mkdir -p "$STAGE/tests" "$STAGE/scripts/cluster"
    # repo tests/ 内容（保持 tests/ 顶层目录，上传后与 repo 布局一致）
    (cd "$REPO_TESTS" && tar cf - --exclude=_gen_* --exclude=.pytest_cache \
        --exclude=__pycache__ --exclude=outputs --exclude='*.root' .) \
        | (cd "$STAGE/tests" && tar xf -)
    for t in $TOOLS; do cp "$HERE/$t" "$STAGE/scripts/cluster/"; done
    echo "已生成 $STAGE/（tests/ 全套 + scripts/cluster/ 工具）"
    HOST="${CLUSTER_ROOT%%:*}"; DEST="${CLUSTER_ROOT#*:}"
    echo "上传示例（先 ssh 确认可达）:"
    echo "  rsync -av $STAGE/ $HOST:$DEST/"
    echo "  # 或: scp -r $STAGE/tests $STAGE/scripts $HOST:$DEST/"
}

push() {
    echo "rsync repo tests/ -> $CLUSTER_TESTS"
    rsync -av --delete $EXCLUDES "$REPO_TESTS/" "$CLUSTER_TESTS/"
    echo "rsync cluster 工具 -> $CLUSTER_TOOLS"
    for t in $TOOLS; do rsync -av "$HERE/$t" "$CLUSTER_TOOLS/"; done
    rsync -av "$HERE/README.md" "$CLUSTER_TOOLS/"
}

pull() {
    mkdir -p "$HERE/logs"
    HOST="${CLUSTER_ROOT%%:*}"; D="${CLUSTER_ROOT#*:}"
    # sbatch 日志默认落在提交时 cwd（README 约定在 CTPWA_ROOT 下提交）
    rsync -av "$HOST:$D/log_*.out" "$HERE/logs/" 2>/dev/null \
        || echo "拉取失败（检查 CLUSTER_ROOT 与 ssh）；日志也可手动拷到 ./logs/"
}

case "$MODE" in
    pack) pack ;;
    push) push ;;
    pull) pull ;;
    *) echo "用法: $0 [pack|push|pull]"; exit 1 ;;
esac
