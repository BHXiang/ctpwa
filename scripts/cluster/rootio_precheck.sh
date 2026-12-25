#!/usr/bin/env bash
# rootio 本地/集群节点预检（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §7.5）
#
# 用法：
#   bash scripts/cluster/rootio_precheck.sh [--inprocess-probe] [--cache-dir DIR]
#
# 检查项：
#   * g++ / root-config / 目标 ROOT 头文件 / libCore / 版本与 libdir；
#   * rootio 缓存目录可写（默认 ~/.cache/ctpwa/rootio，可用 CTPWA_ROOTIO_CACHE 覆盖）；
#   * 现场编译或命中缓存 + 干净环境自检（runtime --ensure --format tsv）；
#   * helper 二进制可执行且不链接 ROOT/Python/torch；
#   * 可选 --inprocess-probe：显式 in-process opt-in 的真实环境探针（只读检查，不修改配置）。
#
# 退出码：0 = PASS（可能有 WARN）；1 = FAIL。
# 说明：本脚本不替代集群统一测试阶段的作业 smoke；只做节点能力/环境预检。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

INPROCESS_PROBE=0
CACHE_DIR="${CTPWA_ROOTIO_CACHE:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --inprocess-probe) INPROCESS_PROBE=1; shift ;;
        --cache-dir) CACHE_DIR="${2:?--cache-dir 需要参数}"; shift 2 ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

FAIL=0
WARN=0
ok()   { printf '  [OK]   %s\n' "$*"; }
warn() { printf '  [WARN] %s\n' "$*"; WARN=$((WARN + 1)); }
fail() { printf '  [FAIL] %s\n' "$*"; FAIL=$((FAIL + 1)); }

echo "== rootio precheck (repo=$ROOT) =="

# 1) 工具链
PY="${CTPWA_PYTHON_EXE:-python3}"
if command -v "$PY" >/dev/null 2>&1; then ok "python: $($PY -V 2>&1)"; else fail "python not found: $PY"; fi
CXX="${CXX:-g++}"
if command -v "$CXX" >/dev/null 2>&1; then ok "compiler: $($CXX --version 2>/dev/null | head -1)"; else fail "compiler not found: $CXX (rootio 需现场编译或预热缓存)"; fi
RC="${CTPWA_ROOT_CONFIG:-}"
if [[ -z "$RC" ]]; then
    RC="$(command -v root-config 2>/dev/null || true)"
fi
if [[ -n "$RC" && -x "$RC" ]]; then
    ok "root-config: $RC"
else
    fail "root-config not found (设置 CTPWA_ROOT_CONFIG / ROOTSYS / CONDA_PREFIX / PATH)"
fi

if [[ -n "$RC" && -x "$RC" ]]; then
    RV="$("$RC" --version 2>/dev/null || echo '')"
    RP="$("$RC" --prefix 2>/dev/null || echo '')"
    RL="$("$RC" --libdir 2>/dev/null || echo '')"
    RI="$("$RC" --incdir 2>/dev/null || echo '')"
    ok "ROOT version=$RV prefix=$RP libdir=$RL incdir=$RI"
    [[ -f "$RI/TFile.h" ]] && ok "TFile.h present" || fail "missing $RI/TFile.h"
    if [[ -f "$RI/RVersion.h" || -f "$RI/ROOT/RVersion.hxx" ]]; then
        ok "RVersion header present"
    else
        warn "RVersion.h / ROOT/RVersion.hxx not found under $RI (admission may still parse libCore)"
    fi
    if compgen -G "$RL/libCore.so*" >/dev/null; then ok "libCore under $RL"; else fail "no libCore.so* under $RL"; fi
fi

# 2) 缓存目录
if [[ -z "$CACHE_DIR" ]]; then
    CACHE_DIR="${HOME:-/tmp}/.cache/ctpwa/rootio"
fi
export CTPWA_ROOTIO_CACHE="$CACHE_DIR"
if mkdir -p "$CACHE_DIR" 2>/dev/null && [[ -w "$CACHE_DIR" ]]; then
    ok "cache dir writable: $CACHE_DIR"
else
    fail "cache dir not writable: $CACHE_DIR (set CTPWA_ROOTIO_CACHE to a writable path)"
fi

# 3) runtime --ensure（编译/命中缓存 + 干净环境自检 + 产物准入）
if [[ "$FAIL" -eq 0 ]]; then
    echo "-- runtime --ensure (may compile rootio on cold cache) --"
    if OUT="$("$PY" "$ROOT/ctpwa/rootio_runtime.py" --ensure --format tsv 2>"$CACHE_DIR/precheck-stderr.log")"; then
        while IFS=$'\t' read -r k v; do
            case "$k" in
                so_path|root_version|cache_hit|compile_seconds|helper_path) printf '  %-16s %s\n' "$k" "$v" ;;
            esac
        done <<< "$OUT"
        SO="$(printf '%s\n' "$OUT" | awk -F'\t' '$1 == "so_path" { print $2; exit }')"
        if [[ -n "$SO" && -f "$SO" ]]; then ok "rootio.so present: $SO"; else fail "descriptor missing/invalid so_path"; fi
    else
        fail "runtime --ensure failed; stderr tail:"
        tail -20 "$CACHE_DIR/precheck-stderr.log" 2>/dev/null | sed 's/^/    /'
    fi
fi

# 4) helper 二进制依赖检查
HELPER="${CTPWA_ROOTIO_HELPER:-$ROOT/ctpwa/bin/ctpwa-rootio-helper}"
if [[ -x "$HELPER" ]]; then
    if command -v ldd >/dev/null 2>&1; then
        BAD="$(ldd "$HELPER" 2>/dev/null | grep -Ei 'libCore|libRIO|libTree|libHist|libMatrix|libPhysics|libMathCore|libpython|libtorch|libc10' || true)"
        if [[ -z "$BAD" ]]; then ok "helper ldd clean (no ROOT/Python/torch): $HELPER"; else fail "helper links forbidden libraries: $BAD"; fi
    else
        warn "ldd not available; skip helper dependency audit"
    fi
else
    warn "helper binary not found at $HELPER (runtime may compile on demand if g++ available)"
fi

# 5) 可选：in-process 真实环境探针（仅显式 opt-in 路径）
if [[ "$INPROCESS_PROBE" -eq 1 ]]; then
    echo "-- inprocess probe (explicit opt-in) --"
    if "$PY" "$ROOT/ctpwa/rootio_runtime.py" --ensure --mode inprocess --probe-only --parent-pid "$$" >"$CACHE_DIR/precheck-probe.log" 2>&1; then
        ok "in-process probe passed (same ABI stack; opt-in only)"
    else
        warn "in-process probe failed; default helper remains the supported path (see $CACHE_DIR/precheck-probe.log)"
        tail -10 "$CACHE_DIR/precheck-probe.log" 2>/dev/null | sed 's/^/    /'
    fi
fi

echo "== summary: FAIL=$FAIL WARN=$WARN =="
if [[ "$FAIL" -ne 0 ]]; then
    echo "rootio precheck: FAIL"
    exit 1
fi
echo "rootio precheck: PASS"
