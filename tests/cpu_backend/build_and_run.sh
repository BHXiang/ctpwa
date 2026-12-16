#!/usr/bin/env bash
# build_and_run.sh — 构建并运行 CPU 后端基础层单测
#
# 只依赖 g++ + OpenMP + torch 的头文件（不需要 CUDA、不需要 GPU、不需要 BLAS）。
# 用法:
#   bash tests/cpu_backend/build_and_run.sh
#   OMP_NUM_THREADS=1 bash tests/cpu_backend/build_and_run.sh   # 验证与线程数无关

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-g++}"
OUT="${ROOT}/build/cpu_backend"

# torch 头文件路径（ComplexType.h 用 torch::kComplexDouble 等常量）
TORCH_INC="$(python3 -c 'import torch.utils.cpp_extension as c; print(" ".join("-I"+p for p in c.include_paths()))' 2>/dev/null)"
PY_INC="-I$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"

mkdir -p "${OUT}"

echo "[build] ${CXX} -> ${OUT}/test_backend"
# shellcheck disable=SC2086
"${CXX}" -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU \
    -Wall -Wextra -Wno-unused-parameter \
    -DCTPWA_DOUBLE_COMPLEX \
    -I"${ROOT}/include" \
    -I"${ROOT}/include/config" \
    -I"${ROOT}/include/model" \
    -I"${ROOT}/include/device" \
    -I"${ROOT}/include/amplitude" \
    -I"${ROOT}/include/parameters" \
    -I"${ROOT}/include/fit" \
    -I"${ROOT}/include/io" \
    -I"${ROOT}/include/output" \
    -I"${ROOT}/include/app" \
    -I"${ROOT}/include/cpu_shims" ${TORCH_INC} \
    -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
    "${ROOT}/src/device/Backend.cpp" \
    "${ROOT}/tests/cpu_backend/test_backend.cpp" \
    -o "${OUT}/test_backend"

echo "[run] OMP_NUM_THREADS=${OMP_NUM_THREADS:-<default>}"
"${OUT}/test_backend"

echo "[build] ${CXX} -> ${OUT}/test_dev_buffer"
"${CXX}" -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU \
    -Wall -Wextra -Wno-unused-parameter \
    -DCTPWA_DOUBLE_COMPLEX \
    -I"${ROOT}/include" \
    -I"${ROOT}/include/device" \
    -I"${ROOT}/include/fit" \
    -I"${ROOT}/include/cpu_shims" ${TORCH_INC} \
    -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
    "${ROOT}/src/device/Backend.cpp" \
    "${ROOT}/tests/cpu_backend/test_dev_buffer.cpp" \
    -o "${OUT}/test_dev_buffer"

echo "[run] test_dev_buffer"
"${OUT}/test_dev_buffer"

echo "[build] ${CXX} -> ${OUT}/test_memory_layout"
"${CXX}" -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
    -I"${ROOT}/include/device" \
    "${ROOT}/tests/cpu_backend/test_memory_layout.cpp" \
    -o "${OUT}/test_memory_layout"

echo "[run] test_memory_layout"
"${OUT}/test_memory_layout"

# ---- 衰变描述类型（P3）：纯 host 单测，不链接 Backend.cpp、不需要 torch ----
# 用 -x c++ 让 g++ 认 .cu 扩展名（与 setup.py 的 CPU 影子源文件同一手法）。
echo "[build] ${CXX} -> ${OUT}/test_decay_desc"
"${CXX}" -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
    -I"${ROOT}/include" \
    -I"${ROOT}/include/config" \
    -I"${ROOT}/include/model" \
    -I"${ROOT}/include/device" \
    -I"${ROOT}/include/amplitude" \
    -I"${ROOT}/include/parameters" \
    -I"${ROOT}/include/fit" \
    -I"${ROOT}/include/io" \
    -I"${ROOT}/include/output" \
    -I"${ROOT}/include/app" \
    -I"${ROOT}/include/cpu_shims" \
    -x c++ "${ROOT}/src/config/DecayDesc.cu" -x none \
    "${ROOT}/tests/cpu_backend/test_decay_desc.cpp" \
    -o "${OUT}/test_decay_desc"

# RootResultWriter 的独立写出/读回需要 ROOT
ROOT_INC="$(root-config --incdir 2>/dev/null || echo "")"
if [[ -n "${ROOT_INC}" ]]; then
    echo "[build] ${CXX} -> ${OUT}/test_rejection_sampler"
"${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
    -DCTPWA_DOUBLE_COMPLEX \
    -I"${ROOT}/include" -I"${ROOT}/include/io" \
    ${TORCH_INC} ${PY_INC} \
    -x c++ "${ROOT}/src/io/RejectionSampler.cu" -x none \
    "${ROOT}/tests/cpu_backend/test_rejection_sampler.cpp" \
    -L"$(python3 -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))')" \
    -L"$(python3 -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')" \
    -ltorch -ltorch_cpu -lc10 -lpython3.12 \
    -Wl,-rpath,"$(python3 -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')" -Wl,-rpath,"$(python3 -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))')" \
    -o "${OUT}/test_rejection_sampler"
echo "[run] test_rejection_sampler"
"${OUT}/test_rejection_sampler"

echo "[build] ${CXX} -> ${OUT}/test_result_writer"
    "${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
        -DCTPWA_DOUBLE_COMPLEX \
        -I"${ROOT}/include" -I"${ROOT}/include/device" -I"${ROOT}/include/output" \
        -I"${ROOT}/include/amplitude" -I"${ROOT}/include/cpu_shims" \
        -I"${ROOT_INC}" ${TORCH_INC} ${PY_INC} \
        -x c++ "${ROOT}/src/output/RootResultWriter.cu" -x none \
        -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
        "${ROOT}/src/device/Backend.cpp" \
        "${ROOT}/tests/cpu_backend/test_result_writer.cpp" \
        $(root-config --libs) -lCore -lRIO -lHist -lTree -lMatrix -lPhysics \
        -o "${OUT}/test_result_writer"
    echo "[run] test_result_writer"
    "${OUT}/test_result_writer" "${OUT}/test_result_writer.root"
else
    echo "[skip] root-config 不可用，跳过 test_result_writer"
fi

echo "[build] ${CXX} -> ${OUT}/test_event_counts"
"${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
    -I"${ROOT}/include" -I"${ROOT}/include/fit" -I"${ROOT}/include/device" \
    -I"${ROOT}/include/cpu_shims" ${TORCH_INC} ${PY_INC} \
    "${ROOT}/tests/cpu_backend/test_event_counts.cpp" \
    -x c++ "${ROOT}/src/fit/EventCounts.cu" -x none \
    -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
    "${ROOT}/src/device/Backend.cpp" \
    -o "${OUT}/test_event_counts"
echo "[run] test_event_counts"
"${OUT}/test_event_counts"

echo "[build] ${CXX} -> ${OUT}/test_phsp_chunk"
"${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
    -I"${ROOT}/include/fit" \
    "${ROOT}/tests/cpu_backend/test_phsp_chunk.cpp" \
    -o "${OUT}/test_phsp_chunk"
echo "[run] test_phsp_chunk"
"${OUT}/test_phsp_chunk"

echo "[build] ${CXX} -> ${OUT}/test_output_window"
"${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
    -DCTPWA_DOUBLE_COMPLEX \
    -I"${ROOT}/include" -I"${ROOT}/include/device" -I"${ROOT}/include/output" \
    -I"${ROOT}/include/cpu_shims" ${TORCH_INC} \
    -x c++ "${ROOT}/src/output/OutputWorkspace.cu" -x none \
    -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
    "${ROOT}/src/device/Backend.cpp" \
    "${ROOT}/tests/cpu_backend/test_output_window.cpp" \
    -o "${OUT}/test_output_window"
echo "[run] test_output_window"
"${OUT}/test_output_window"

echo "[run] test_decay_desc"
"${OUT}/test_decay_desc"

# ---- 全同粒子置换拓扑（P3/P5）：纯 host 单测，供显存预检的 nSigma ----
echo "[build] ${CXX} -> ${OUT}/test_perm_topology"
"${CXX}" -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
    -I"${ROOT}/include" \
    -I"${ROOT}/include/config" \
    -I"${ROOT}/include/amplitude" \
    -I"${ROOT}/include/device" \
    -x c++ "${ROOT}/src/amplitude/PermTopology.cu" -x none \
    "${ROOT}/tests/cpu_backend/test_perm_topology.cpp" \
    -o "${OUT}/test_perm_topology"

echo "[run] test_perm_topology"
"${OUT}/test_perm_topology"
