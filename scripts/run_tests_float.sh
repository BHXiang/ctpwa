#!/usr/bin/env bash
# 原生 CTPWA_COMPLEX=float 构建的回归门禁（默认 run_tests.sh 只编 double）。
#
#   bash scripts/run_tests_float.sh
#
# 注意：脚本会把 ctpwa/_cuda.so 重新编成 float 版（覆盖现有 double 产物）。
# 跑完若要回到 double：CTPWA_BACKEND=cuda MAX_JOBS=4 python3 setup.py build_ext --inplace
#
# 选择方式：按 marker/目录查询（native_float 回归 + 触及 float 上转/矩阵/写出路径的
# 场景/功能测试），不再手工列举旧根目录文件；新文件按目录自动纳入后需确认是否
# 属于 float 覆盖范围（可加 marker）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "SKIP: 没有 nvcc，无法构建 float CUDA 后端" >&2
    exit 0
fi
if ! python3 -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
    echo "SKIP: 没有可用 GPU（float .so 只能在 CUDA 后端运行）" >&2
    exit 0
fi

echo "=== 构建 CTPWA_COMPLEX=float / CUDA 后端 ==="
CTPWA_BACKEND=cuda CTPWA_COMPLEX=float CTPWA_GLIBCXX_ASSERTIONS=1 \
    MAX_JOBS="${MAX_JOBS:-4}" python3 setup.py build_ext --inplace

echo "=== float 回归（原生 float 上转/越界 + free_phsp 矩阵/份额/写出）==="
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export CTPWA_DEVICE=cuda CTPWA_QUIET=1
RUNID="${CTPWA_ARTIFACT_RUN:-$(date +%Y%m%d-%H%M%S)}"
export CTPWA_REPORT_JSON="$ROOT/build/pytest-artifacts/float-$RUNID.json"

# 目录/marker 驱动：native_float + 触及上转/矩阵/写出路径的文件。
# 对应旧 float 回归目标（test_native_float / test_free_phsp* / test_matrix_errors /
# test_write_result_robustness / test_read_interference_example）迁移后的文件：
#   test_free_phsp*  -> scenarios/test_streaming_phsp.py
#   test_matrix_errors（过程） -> scenarios/test_fit_fraction.py
#   test_matrix_errors（API）  -> functional/test_fit_fraction_api.py
#   test_read_interference_example -> scenarios/test_fit_fraction.py
#   test_write_result_robustness（CPU） -> functional/test_write_robustness.py
TARGETS=(
    tests/scenarios/test_native_float.py
    tests/scenarios/test_streaming_phsp.py
    tests/scenarios/test_fit_fraction.py
    tests/functional/test_fit_fraction_api.py
    tests/functional/test_write_robustness.py
)
EXISTING=()
for f in "${TARGETS[@]}"; do
    if [[ -f "$f" ]]; then EXISTING+=("$f"); else echo "WARN: 缺少 $f（迁移后的目标文件路径）" >&2; fi
done
if [[ ${#EXISTING[@]} -eq 0 ]]; then
    echo "❌ 没有可运行的 float 回归目标" >&2
    exit 2
fi
python3 -m pytest "${EXISTING[@]}" -q --tb=short -ra
