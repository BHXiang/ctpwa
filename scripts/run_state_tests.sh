#!/usr/bin/env bash
# M2/2B：EventData / AnalysisState / FitSnapshot host 单测（不依赖 GPU/.so）
#
# 用法：bash scripts/run_state_tests.sh
# 构建产物：build/cpu_backend/test_analysis_state（gitignored）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TORCH_INC="$(python3 -c 'import torch.utils.cpp_extension as c; print(" ".join("-I"+p for p in c.include_paths()))')"
TORCH_LIB="$(python3 -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
CONDA="${CONDA_PREFIX:-/usr/local}"

mkdir -p build/cpu_backend
g++ -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
  -Wall -Wextra -Wno-unused-parameter \
  -Iinclude/cpu_shims -Iinclude -Iinclude/config -Iinclude/model -Iinclude/device \
  -Iinclude/amplitude -Iinclude/parameters -Iinclude/fit -Iinclude/io -Iinclude/output -Iinclude/app \
  -I"$CONDA/include" $TORCH_INC \
  -x c++ src/app/EventData.cu -x none -x c++ src/app/AnalysisState.cu -x none \
  -x c++ src/fit/EventCounts.cu -x none -x c++ src/device/AllocLedger.cu -x none \
  -x c++ src/config/Config.cu -x none \
  src/device/Backend.cpp tests/cpu_backend/test_analysis_state.cpp \
  -L"$TORCH_LIB" -L"$CONDA/lib" -ltorch -ltorch_cpu -lc10 -lyaml-cpp \
  -Wl,-rpath,"$TORCH_LIB" -Wl,-rpath,"$CONDA/lib" \
  -o build/cpu_backend/test_analysis_state

./build/cpu_backend/test_analysis_state
