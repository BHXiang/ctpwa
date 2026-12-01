#!/usr/bin/env bash
# output/ 纯度检查（方案 §7.3 的硬判据）
#
# 规则：`src/output/` 与 `include/output/` 里**不允许出现 `analysis`**。
# 出现就说明切漏了——只是把长函数分成几段，共享的仍是 analysis 的成员，
# 互相关联的错误一点没少，反而多两个跨文件依赖。
#
# 允许的例外：注释里提到 analysis 是正常的（解释契约），所以只检查**代码行**。
#
# 用法：
#   bash scripts/check_output_purity.sh            # 有事就 exit 1
#   bash scripts/check_output_purity.sh --verbose  # 打印命中的行
set -uo pipefail
cd "$(dirname "$0")/.."
VERBOSE=false
[[ "${1:-}" == "--verbose" ]] && VERBOSE=true

mapfile -t HITS < <(
    grep -rn --include='*.cu' --include='*.cpp' --include='*.h' --include='*.cuh' \
        '\banalysis\b' src/output include/output 2>/dev/null \
        | awk -F: '
            {
                file=$1; line=$2; rest=$0
                sub(/^[^:]*:[^:]*:/, "", rest)
                gsub(/^[ \t]+/, "", rest)
                if (rest ~ /^\/\// || rest ~ /^\*/ || rest ~ /^\/\*/) next
                code=rest; sub(/\/\/.*/, "", code)
                if (code !~ /analysis/) next
                print file ":" line ":" rest
            }'
)

if (( ${#HITS[@]} == 0 )); then
    echo "通过: output/ 里没有 analysis 依赖（§7.3）。"
    exit 0
fi

echo "失败: output/ 里出现了 analysis（§7.3 要求 output/ 只吃 FitResult）:"
for h in "${HITS[@]}"; do
    $VERBOSE || echo "  $h"
    $VERBOSE && echo "  $h"
done
echo "  修法：把计算留在 analysis（app/），output/ 只保留吃 FitResult 的写入器。""
exit 1
