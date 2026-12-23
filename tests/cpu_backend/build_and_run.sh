#!/usr/bin/env bash
# build_and_run.sh — 构建并运行 CPU 后端基础层单测
#
# 只依赖 g++ + OpenMP + torch 的头文件 + yaml-cpp（不需要 CUDA、不需要 GPU、不需要 BLAS）。
# rootio 纯 host 测试（test_result_writer / test_data_reader）自身不链 ROOT，但运行期
# 经 helper 访问目标 ROOT（root-config / CTPWA_ROOT_CONFIG），缓存默认 build/rootio_cache。
# 用法:
#   bash tests/cpu_backend/build_and_run.sh
#   bash tests/cpu_backend/build_and_run.sh --pure-host-only  # 仅模型层纯 host 单测（无 torch/CUDA）
#   OMP_NUM_THREADS=1 bash tests/cpu_backend/build_and_run.sh   # 验证与线程数无关

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-g++}"
OUT="${ROOT}/build/cpu_backend"
HOST_ONLY=0
if [[ "${1:-}" == "--pure-host-only" ]]; then
    HOST_ONLY=1
fi

# torch 头文件路径（ComplexType.h 用 torch::kComplexDouble 等常量）
TORCH_INC="$(python3 -c 'import torch.utils.cpp_extension as c; print(" ".join("-I"+p for p in c.include_paths()))' 2>/dev/null)"
PY_INC="-I$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
PREFIX="${CONDA_PREFIX:-$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null || true)}"

mkdir -p "${OUT}"

# rootio 运行期 fixture：缓存/日志落在仓库 build/ 下（不依赖可写 $HOME/.cache）；
# 运行期入口用独立脚本（不用 python -m ctpwa.*）；ROOT 由 runtime 按目标环境发现。
export CTPWA_ROOTIO_CACHE="${CTPWA_ROOTIO_CACHE:-${ROOT}/build/rootio_cache}"
export CTPWA_PYTHON_EXE="${CTPWA_PYTHON_EXE:-$(command -v python3 || true)}"
export CTPWA_ROOTIO_RUNTIME="${CTPWA_ROOTIO_RUNTIME:-${ROOT}/ctpwa/rootio_runtime.py}"

# ---- 模型层纯 host 单测（M1 底座修复）----
# 明确不传 torch / CUDA 的 include 或 lib：
#   * 仅 host 源：Config / CouplingMatrix / ModelHost / DecayDesc / ParameterPlan /
#     Info / Resonance / CustomExpr / ResModel / PermTopology / Polarization /
#     AmpProgram (+ yaml-cpp；AmpProgram 为纯 host 不可变蓝图)；
#   * include/cpu_shims 只作 thrust 头垫片（CustomExpr/ResModel 的 host 编译），
#     不链接任何 torch/CUDA 运行库；DecayInfo 构造不进入设备运行期。
# 也可单独运行（不编译其余需要 torch 的 target）：
#   bash tests/cpu_backend/build_and_run.sh --pure-host-only
build_test_model_host_only() {
    local prefix="${CONDA_PREFIX:-$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null || true)}"
    local inc_dir="" lib_dir=""
    for d in "${prefix}/include" /usr/local/include /usr/include; do
        if [[ -n "${d}" && -f "${d}/yaml-cpp/yaml.h" ]]; then inc_dir="${d}"; break; fi
    done
    for d in "${prefix}/lib" /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib; do
        if [[ -n "${d}" && ( -e "${d}/libyaml-cpp.so" || -e "${d}/libyaml-cpp.a" ) ]]; then
            lib_dir="${d}"; break
        fi
    done
    if [[ -z "${inc_dir}" || -z "${lib_dir}" ]]; then
        echo "[error] yaml-cpp not found (include=${inc_dir:-?}, lib=${lib_dir:-?})" >&2
        return 1
    fi

    echo "[build] ${CXX} -> ${OUT}/test_model_host_only (pure host: no torch/CUDA include/lib)"
    "${CXX}" -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
        -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
        -I"${ROOT}/include/cpu_shims" \
        -I"${ROOT}/include" \
        -I"${ROOT}/include/config" \
        -I"${ROOT}/include/model" \
        -I"${ROOT}/include/device" \
        -I"${ROOT}/include/amplitude" \
        -I"${inc_dir}" \
        -x c++ "${ROOT}/src/config/Config.cu" -x none \
        -x c++ "${ROOT}/src/config/CouplingMatrix.cu" -x none \
        -x c++ "${ROOT}/src/config/ModelHost.cu" -x none \
        -x c++ "${ROOT}/src/config/DecayDesc.cu" -x none \
        -x c++ "${ROOT}/src/config/ParameterPlan.cu" -x none \
        -x c++ "${ROOT}/src/config/Info.cu" -x none \
        -x c++ "${ROOT}/src/model/Resonance.cu" -x none \
        -x c++ "${ROOT}/src/model/CustomExpr.cu" -x none \
        -x c++ "${ROOT}/src/model/ResModel.cu" -x none \
        -x c++ "${ROOT}/src/amplitude/PermTopology.cu" -x none \
        -x c++ "${ROOT}/src/amplitude/Polarization.cu" -x none \
        -x c++ "${ROOT}/src/runtime/AmpProgram.cu" -x none \
        "${ROOT}/tests/cpu_backend/test_model_host_only.cpp" \
        -L"${lib_dir}" -Wl,-rpath,"${lib_dir}" -lyaml-cpp \
        -o "${OUT}/test_model_host_only"

    echo "[run] test_model_host_only"
    "${OUT}/test_model_host_only" "${ROOT}"
}

# ---- Phase 2C：ExecutionPlan v2 / MemoryLedger / B3（纯 host 逻辑，无 torch/CUDA 链接）----
# 链接：Config/Info/ParameterPlan/CouplingMatrix/ModelHost/DecayDesc/Resonance/
# CustomExpr/ResModel/PermTopology/Polarization/AmpProgram/ExecutionPlan/
# DeviceManager + CPU Backend/AllocLedger + yaml-cpp。注意：Backend.h → ComplexType.h
# 传递包含 torch/types.h（仅头文件常量，不链接 torch 库）；故与 test_backend 一样
# 传 TORCH_INC，但不链接任何 torch 库。
build_test_fit_execution_plan() {
    local prefix="${CONDA_PREFIX:-$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null || true)}"
    local inc_dir="" lib_dir=""
    for d in "${prefix}/include" /usr/local/include /usr/include; do
        if [[ -n "${d}" && -f "${d}/yaml-cpp/yaml.h" ]]; then inc_dir="${d}"; break; fi
    done
    for d in "${prefix}/lib" /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib; do
        if [[ -n "${d}" && ( -e "${d}/libyaml-cpp.so" || -e "${d}/libyaml-cpp.a" ) ]]; then
            lib_dir="${d}"; break
        fi
    done
    if [[ -z "${inc_dir}" || -z "${lib_dir}" ]]; then
        echo "[error] yaml-cpp not found (include=${inc_dir:-?}, lib=${lib_dir:-?})" >&2
        return 1
    fi

    echo "[build] ${CXX} -> ${OUT}/test_fit_execution_plan (pure host: no torch/CUDA)"
    # shellcheck disable=SC2086
    "${CXX}" -std=c++17 -O2 -pthread -Wall -Wextra -Wno-unused-parameter \
        -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
        -I"${ROOT}/include/cpu_shims" \
        -I"${ROOT}/include" \
        -I"${ROOT}/include/config" \
        -I"${ROOT}/include/model" \
        -I"${ROOT}/include/device" \
        -I"${ROOT}/include/amplitude" \
        -I"${ROOT}/include/runtime" \
        -I"${inc_dir}" ${TORCH_INC} \
        -x c++ "${ROOT}/src/config/Config.cu" -x none \
        -x c++ "${ROOT}/src/config/CouplingMatrix.cu" -x none \
        -x c++ "${ROOT}/src/config/ModelHost.cu" -x none \
        -x c++ "${ROOT}/src/config/DecayDesc.cu" -x none \
        -x c++ "${ROOT}/src/config/ParameterPlan.cu" -x none \
        -x c++ "${ROOT}/src/config/Info.cu" -x none \
        -x c++ "${ROOT}/src/model/Resonance.cu" -x none \
        -x c++ "${ROOT}/src/model/CustomExpr.cu" -x none \
        -x c++ "${ROOT}/src/model/ResModel.cu" -x none \
        -x c++ "${ROOT}/src/amplitude/PermTopology.cu" -x none \
        -x c++ "${ROOT}/src/amplitude/Polarization.cu" -x none \
        -x c++ "${ROOT}/src/runtime/AmpProgram.cu" -x none \
        -x c++ "${ROOT}/src/runtime/ExecutionPlan.cu" -x none \
        -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
        -x c++ "${ROOT}/src/device/DeviceManager.cu" -x none \
        "${ROOT}/src/device/Backend.cpp" \
        "${ROOT}/tests/cpu_backend/test_fit_execution_plan.cpp" \
        -L"${lib_dir}" -Wl,-rpath,"${lib_dir}" -lyaml-cpp \
        -o "${OUT}/test_fit_execution_plan"

    echo "[run] test_fit_execution_plan"
    "${OUT}/test_fit_execution_plan" "${ROOT}/tests/configs"
}

if [[ "${HOST_ONLY}" == "1" ]]; then
    build_test_model_host_only
    # 单纯 host-only 模式下若 torch 头不可用则跳过（本 target 因 Backend.h 传递包含
    # torch/types.h 需要 TORCH_INC；不链接 torch 库）。
    if [[ -n "${TORCH_INC}" ]]; then
        build_test_fit_execution_plan
    else
        echo "[skip] torch headers unavailable; skip test_fit_execution_plan"
    fi
    exit 0
fi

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

echo "[build] ${CXX} -> ${OUT}/test_rejection_sampler"
"${CXX}" -std=c++17 -O2 -DCTPWA_BACKEND_CPU \
    -DCTPWA_DOUBLE_COMPLEX \
    -I"${ROOT}/include" -I"${ROOT}/include/io" \
    -I"${ROOT}/include/config" -I"${ROOT}/include/model" \
    -I"${ROOT}/include/amplitude" -I"${ROOT}/include/device" \
    -I"${ROOT}/include/runtime" -I"${ROOT}/include/cpu_shims" \
    -I"${PREFIX}/include" \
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

# RootResultWriter 独立写出/读回（rootio v2）：纯 host 二进制，不 include/link
# ROOT、Python 或 torch。harness 先调独立 runtime CLI（ctpwa/rootio_runtime.py
# --ensure --format tsv）构建/定位 rootio.so，再起最小 C++ helper（UDS + 干净环境）
# 并显式 bind(desc)；二进制不能读 ROOT 文件，由 verify_result_writer.py（uproot）
# 读回校验 schema v1.0 / 数值 / 2D 布局。无需 root-config。
build_test_result_writer() {
    local workdir="${OUT}/rootio_harness"
    mkdir -p "${workdir}"
    echo "[build] ${CXX} -> ${OUT}/test_result_writer (pure host: no ROOT/torch/Python link)"
    "${CXX}" -std=c++17 -O2 -pthread \
        -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
        -I"${ROOT}/include/cpu_shims" \
        -I"${ROOT}/include" \
        -I"${ROOT}/include/amplitude" \
        -I"${ROOT}/include/device" \
        -I"${ROOT}/include/output" \
        -I"${ROOT}/include/rootio" \
        -I"${ROOT}/tests/cpu_backend" \
        -x c++ "${ROOT}/src/output/RootResultWriter.cu" -x none \
        "${ROOT}/src/rootio/RootIO.cpp" \
        "${ROOT}/src/rootio/RootIOBackendHelper.cpp" \
        "${ROOT}/src/rootio/RootIOBackendInprocess.cpp" \
        "${ROOT}/tests/cpu_backend/test_result_writer.cpp" \
        -ldl \
        -o "${OUT}/test_result_writer"
    echo "[run] test_result_writer"
    CTPWA_ROOTIO_TEST_WORKDIR="${workdir}" \
        "${OUT}/test_result_writer" "${OUT}/test_result_writer.root" "${ROOT}"
    echo "[verify] verify_result_writer.py (uproot)"
    python3 "${ROOT}/tests/cpu_backend/verify_result_writer.py" \
        "${OUT}/test_result_writer.root" "${OUT}/test_result_writer.root.interf.root"
}
build_test_result_writer

# DataReader 的 ROOT 输入回归（fileinfo 3+N 修复/畸形回退/权重/初态合成）：
# 同样纯 host 二进制（不 include/link ROOT/Python/torch），harness 走 helper。
build_test_data_reader() {
    local workdir="${OUT}/rootio_harness"
    mkdir -p "${workdir}"
    echo "[build] ${CXX} -> ${OUT}/test_data_reader (pure host: no ROOT/torch/Python link)"
    "${CXX}" -std=c++17 -O2 -pthread \
        -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
        -I"${ROOT}/include/cpu_shims" \
        -I"${ROOT}/include" \
        -I"${ROOT}/include/amplitude" \
        -I"${ROOT}/include/device" \
        -I"${ROOT}/include/io" \
        -I"${ROOT}/include/rootio" \
        -I"${ROOT}/tests/cpu_backend" \
        -x c++ "${ROOT}/src/io/DataReader.cu" -x none \
        "${ROOT}/src/rootio/RootIO.cpp" \
        "${ROOT}/src/rootio/RootIOBackendHelper.cpp" \
        "${ROOT}/src/rootio/RootIOBackendInprocess.cpp" \
        "${ROOT}/tests/cpu_backend/test_data_reader.cpp" \
        -ldl \
        -o "${OUT}/test_data_reader"
    echo "[run] test_data_reader"
    CTPWA_ROOTIO_TEST_WORKDIR="${workdir}" \
        "${OUT}/test_data_reader" "${workdir}" "${ROOT}"
}
build_test_data_reader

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

# ---- 模型层纯 host 单测（M1 底座修复）----
build_test_fit_execution_plan

# ---- Phase 2C：Fit 工作区字节/NLL workspace 报告 + MultiGpuStorage peer 迁移 ----
# 纯 host（CPU 后端），不需要链接 torch/CUDA 库；ComplexType.h 仅需 torch 头。
echo "[build] ${CXX} -> ${OUT}/test_fit_workspace_bytes"
# shellcheck disable=SC2086
"${CXX}" -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
    -Wall -Wextra -Wno-unused-parameter \
    -I"${ROOT}/include" \
    -I"${ROOT}/include/device" \
    -I"${ROOT}/include/fit" \
    -I"${ROOT}/include/output" \
    -I"${ROOT}/include/amplitude" \
    -I"${ROOT}/include/cpu_shims" ${TORCH_INC} \
    -x c++ "${ROOT}/src/output/OutputWorkspace.cu" -x none \
    -x c++ "${ROOT}/src/device/AllocLedger.cu" -x none \
    "${ROOT}/src/device/Backend.cpp" \
    "${ROOT}/tests/cpu_backend/test_fit_workspace_bytes.cpp" \
    -o "${OUT}/test_fit_workspace_bytes"
echo "[run] test_fit_workspace_bytes"
"${OUT}/test_fit_workspace_bytes"

# 纯 host 模型层目标保持在默认路径末尾（test_pure_host_model 契约）。
build_test_model_host_only
